"""MMIRService — the single entry point used by every transport.

Responsibilities:
- Lazy-load text + image indexes.
- Memoise heavy retrievers behind a cache (Redis, with in-process fallback).
- Emit Prometheus metrics for every stage.
- Expose both a sync `search()` API (used by CLI / Streamlit) and an async
  `asearch()` (used by FastAPI).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from functools import cached_property

from . import __version__
from .cache import cache
from .config import NormalizationMode, Settings, VectorStoreBackend, settings as default_settings
from .corpus import Document, NIHImage, load_corpus, load_nih_index
from .exceptions import IndexNotBuiltError
from .indexes import CaptionIndex, DenseIndex, ImageIndex, SparseIndex
from .logging_config import get_logger
from .preprocessing import Preprocessor
from .retrieval import (
    CrossEncoderReranker,
    ImageRetriever,
    MultimodalRetriever,
    TextRetriever,
)
from .retrieval.normalization import CalibrationRegistry
from .retrieval.rag import RAGError, RAGSynthesizer, RAGUnavailable
from .schemas import (
    HealthResponse,
    ImageHit,
    PaperHit,
    RAGRequest,
    RAGResponse,
    SearchMode,
    SearchRequest,
    SearchResult,
)
from .telemetry import indexed_documents, search_latency, search_requests, stage_latency, timer

log = get_logger(__name__)


@dataclass
class MMIRService:
    """Loads indexes once, serves many queries."""

    settings: Settings = field(default_factory=lambda: default_settings)
    _docs: list[Document] = field(default_factory=list)
    _doc_lookup: dict[str, Document] = field(default_factory=dict)
    _preprocessor: Preprocessor | None = None
    _sparse: SparseIndex | None = None
    _dense: DenseIndex | None = None
    _image_index: ImageIndex | None = None
    _image_lookup: dict[str, NIHImage] = field(default_factory=dict)
    _captions: CaptionIndex | None = None
    _rag: RAGSynthesizer | None = None

    # ----- factory ----------------------------------------------------------

    @classmethod
    def create(cls, settings: Settings | None = None, *, eager: bool = True) -> "MMIRService":
        svc = cls(settings=settings or default_settings)
        if eager:
            svc.load_text()
        return svc

    # ----- loaders ----------------------------------------------------------

    def load_text(self) -> None:
        if self._sparse is not None:
            return
        cache_dir = self.settings.cache_dir
        corpus_path = cache_dir / "corpus.jsonl"
        if not corpus_path.exists():
            raise IndexNotBuiltError(
                f"Corpus missing at {corpus_path}. Run `python -m mmir.build` first."
            )
        log.info("Loading corpus + indexes from %s", cache_dir)
        self._docs = load_corpus(corpus_path)
        self._doc_lookup = {d.pmcid: d for d in self._docs}
        self._preprocessor = Preprocessor()
        self._sparse = SparseIndex.load(cache_dir, self._preprocessor)
        try:
            self._dense = DenseIndex.load(cache_dir)
        except IndexNotBuiltError:
            log.warning("Dense index missing — text retrieval will use BM25 only")
            self._dense = None
        # Caption index is optional — only required for FUSED mode.
        try:
            self._captions = CaptionIndex.load(cache_dir)
        except IndexNotBuiltError:
            log.info("Caption index missing — FUSED mode will fall back to text-only")
            self._captions = None

        indexed_documents.labels(modality="papers").set(len(self._docs))

    def load_images(self) -> None:
        if self._image_index is not None:
            return
        try:
            self._image_index = ImageIndex.load(self.settings.cache_dir)
        except IndexNotBuiltError:
            log.warning("Image index missing — image and hybrid modes unavailable")
            return
        self._image_lookup = load_nih_index(
            self.settings.nih_image_dirs, self.settings.nih_metadata_csv,
        )
        indexed_documents.labels(modality="images").set(len(self._image_lookup))

    # ----- retrievers (cached) ----------------------------------------------

    @cached_property
    def _reranker(self) -> CrossEncoderReranker:
        return CrossEncoderReranker()

    @cached_property
    def _calibration(self) -> CalibrationRegistry:
        return CalibrationRegistry(cache_dir=self.settings.cache_dir)

    def _text_retriever(self) -> TextRetriever:
        self.load_text()
        assert self._sparse is not None
        return TextRetriever(
            sparse=self._sparse,
            dense=self._dense,
            reranker=self._reranker,
            doc_lookup=self._doc_lookup,
        )

    def _image_retriever(self) -> ImageRetriever | None:
        self.load_images()
        if self._image_index is None:
            return None
        return ImageRetriever(index=self._image_index, image_lookup=self._image_lookup)

    def _multimodal_retriever(self) -> MultimodalRetriever:
        return MultimodalRetriever(
            text=self._text_retriever(),
            images=self._image_retriever(),
            captions=self._captions,
            calibration=self._calibration,
        )

    def _rag_synth(self) -> RAGSynthesizer:
        if self._rag is None:
            self._rag = RAGSynthesizer()
        return self._rag

    # ----- public search ----------------------------------------------------

    def search(self, request: SearchRequest) -> SearchResult:
        """Synchronous search path (CLI, Streamlit)."""
        # Cache the rendered result so identical follow-ups skip the model.
        ck = (
            request.query, request.mode.value, str(request.k_papers), str(request.k_images),
            str(request.rerank), str(request.alpha),
        )
        cached = cache.get_sync("search", *ck, mode="json")
        if cached is not None:
            res = SearchResult.model_validate(cached)
            res.cache_hit = True
            return res

        res = self._search_impl(request)
        try:
            cache.set_sync(res.model_dump(mode="json"), "search", *ck, mode="json")
        except Exception:  # noqa: BLE001
            pass
        return res

    async def asearch(self, request: SearchRequest) -> SearchResult:
        """Async search path (FastAPI). Cache is async-aware."""
        ck = (
            request.query, request.mode.value, str(request.k_papers), str(request.k_images),
            str(request.rerank), str(request.alpha),
        )
        cached = await cache.get_json("search", *ck)
        if cached is not None:
            res = SearchResult.model_validate(cached)
            res.cache_hit = True
            return res

        res = await asyncio.to_thread(self._search_impl, request)
        try:
            await cache.set_json(res.model_dump(mode="json"), "search", *ck)
        except Exception:  # noqa: BLE001
            pass
        return res

    # ----- implementation ---------------------------------------------------

    def _search_impl(self, request: SearchRequest) -> SearchResult:
        search_requests.labels(mode=request.mode.value).inc()
        t_total = time.perf_counter()
        timings: dict[str, float] = {}
        papers: list[PaperHit] = []
        images: list[ImageHit] = []
        mode = request.mode

        with timer(search_latency, mode=mode.value):
            if mode == SearchMode.FUSED:
                papers = self._fused_papers(request, timings)
                # Always carry parallel image suggestions in FUSED mode too —
                # the UI shows them as a separate evidence panel.
                with timer(stage_latency, stage="image"):
                    t = time.perf_counter()
                    ir = self._image_retriever()
                    if ir is not None and request.k_images > 0:
                        for img, score in ir.retrieve(request.query, k=request.k_images):
                            images.append(self._to_image_hit(img, score))
                    timings["image_ms"] = (time.perf_counter() - t) * 1000

            else:
                if mode in (SearchMode.TEXT, SearchMode.DENSE, SearchMode.HYBRID):
                    t = time.perf_counter()
                    with timer(stage_latency, stage="text"):
                        papers = self._text_papers(request)
                    timings["text_ms"] = (time.perf_counter() - t) * 1000

                if mode in (SearchMode.IMAGE, SearchMode.HYBRID) and request.k_images > 0:
                    t = time.perf_counter()
                    with timer(stage_latency, stage="image"):
                        ir = self._image_retriever()
                        if ir is not None:
                            for img, score in ir.retrieve(request.query, k=request.k_images):
                                images.append(self._to_image_hit(img, score))
                    timings["image_ms"] = (time.perf_counter() - t) * 1000

        timings["total_ms"] = (time.perf_counter() - t_total) * 1000
        return SearchResult(query=request.query, mode=mode, papers=papers,
                            images=images, timings_ms=timings)

    def _text_papers(self, request: SearchRequest) -> list[PaperHit]:
        tr = self._text_retriever()
        use_dense = request.mode == SearchMode.DENSE
        hits = tr.retrieve(request.query, k=request.k_papers,
                           rerank=request.rerank, use_dense=use_dense)
        return [self._to_paper_hit(d, score, label) for d, score, label in hits]

    def _fused_papers(self, request: SearchRequest, timings: dict[str, float]) -> list[PaperHit]:
        mm = self._multimodal_retriever()
        t = time.perf_counter()
        with timer(stage_latency, stage="fusion"):
            fused = mm.per_document_fusion(
                request.query, k=request.k_papers,
                candidates=self.settings.rerank_candidates,
                rerank=request.rerank,
                alpha=request.alpha,
            )
        timings["text_ms"] = (time.perf_counter() - t) * 1000
        return [
            PaperHit(
                pmcid=h.document.pmcid,
                title=h.document.title,
                abstract=h.document.abstract,
                journal=h.document.journal,
                year=h.document.year,
                score=h.fused,
                retriever=f"{h.retriever}+CLIP-cap",
                text_score=h.text_score,
                image_score=h.image_score,
            )
            for h in fused
        ]

    def _to_paper_hit(self, doc: Document, score: float, label: str) -> PaperHit:
        return PaperHit(
            pmcid=doc.pmcid, title=doc.title, abstract=doc.abstract,
            journal=doc.journal, year=doc.year, score=score, retriever=label,
        )

    def _to_image_hit(self, img: NIHImage, score: float) -> ImageHit:
        return ImageHit(
            filename=img.filename,
            path=str(img.path),
            score=score,
            labels=sorted(img.labels),
        )

    # ----- RAG --------------------------------------------------------------

    def summarize(self, request: RAGRequest) -> RAGResponse:
        """Hybrid search then LLM synthesis. Raises RAGUnavailable when no key."""
        s_req = SearchRequest(
            query=request.query,
            k_papers=request.k_papers,
            k_images=request.k_images,
            mode=SearchMode.HYBRID,
            rerank=request.rerank,
        )
        s_res = self.search(s_req)
        synth = self._rag_synth()
        return synth.synthesize(request.query, s_res.papers, s_res.images,
                                include_images=request.include_images)

    async def asummarize(self, request: RAGRequest) -> RAGResponse:
        return await asyncio.to_thread(self.summarize, request)

    # ----- health -----------------------------------------------------------

    def health(self) -> HealthResponse:
        backend_name = self.settings.vector_store.value
        cache_name = "redis" if self.settings.redis_url else "lru"
        rag_enabled = bool(self.settings.anthropic_api_key)
        return HealthResponse(
            status="ok",
            indexes_loaded={
                "sparse": self._sparse is not None,
                "dense": self._dense is not None,
                "image": self._image_index is not None,
                "captions": self._captions is not None,
            },
            n_papers=len(self._docs),
            n_images=len(self._image_lookup),
            n_captions=self._captions.store.count() if self._captions else 0,
            version=__version__,
            vector_store=backend_name,
            cache=cache_name,
            rag_enabled=rag_enabled,
        )
