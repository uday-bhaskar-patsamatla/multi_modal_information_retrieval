"""Multimodal retrieval — both *per-document fusion* and *parallel modalities*.

`per_document_fusion()` is the production path the feedback asked for: each
candidate PMC paper carries BOTH a text score (BM25 → CE) AND an image-side
score (max CLIP similarity over its figure captions). They're calibrated, fused
with α, and ranked together. This produces a single, comparable score per
document instead of two unrelated result lists.

`parallel_modalities()` is still useful when the user wants raw chest-X-ray
search results alongside papers (the dashboard-style view). It does **not**
fuse scores — both modalities are returned as-is, with their own normalised
scales.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import settings
from ..corpus import Document, NIHImage
from ..indexes import CaptionIndex
from ..logging_config import get_logger
from .image import ImageRetriever
from .normalization import CalibrationRegistry, normalize_batch
from .text import TextRetriever

log = get_logger(__name__)


@dataclass(slots=True)
class FusedHit:
    document: Document
    text_score: float                 # raw score from the first-stage text retriever
    image_score: float                # max CLIP caption score for this document
    fused: float                      # final calibrated score, in [0, 1]
    retriever: str                    # which text retriever was used


@dataclass(slots=True)
class MultimodalRetriever:
    text: TextRetriever
    images: ImageRetriever | None
    captions: CaptionIndex | None
    calibration: CalibrationRegistry | None = None

    # ------------------------------------------- per-document late fusion

    def per_document_fusion(self, query: str, k: int = 10,
                            candidates: int = 50,
                            rerank: bool = True,
                            alpha: float | None = None) -> list[FusedHit]:
        """Rank PMC papers using both text and image signal in one ordering.

        For each candidate paper:
        * `text_score` — output of the (BM25 → CE) text retriever
        * `image_score` — max CLIP similarity between the query and any of the
          paper's figure captions (0 if the paper has no figures)
        Both are calibrated to [0, 1] via `mmir.retrieval.normalization` and
        linearly combined with `α`.
        """
        if alpha is None:
            alpha = settings.fusion_alpha

        text_hits = self.text.retrieve(query, k=candidates, rerank=rerank)
        if not text_hits:
            return []

        # Calibrate the text scores.
        text_raw = [s for _, s, _ in text_hits]
        text_label = text_hits[0][2]
        text_norm = normalize_batch(text_raw, retriever=text_label, registry=self.calibration)

        # Caption-side image scores per candidate. Returns 0 for docs that have
        # no caption hit in the top pool.
        candidate_ids = {doc.pmcid for doc, _, _ in text_hits}
        img_raw_per_doc: dict[str, float] = {}
        if self.captions is not None:
            img_raw_per_doc = self.captions.best_score_per_doc(
                query, candidate_ids,
                pool=max(candidates * 4, 200),
            )

        # Calibrate image scores. Use the calibrator named "clip_caption".
        img_raw_list = [img_raw_per_doc.get(doc.pmcid, 0.0) for doc, _, _ in text_hits]
        img_norm = normalize_batch(img_raw_list, retriever="clip_caption",
                                   registry=self.calibration)

        fused: list[FusedHit] = []
        for (doc, raw_t, label), t_n, raw_i, i_n in zip(
            text_hits, text_norm, img_raw_list, img_norm
        ):
            fused.append(FusedHit(
                document=doc,
                text_score=raw_t,
                image_score=raw_i,
                fused=alpha * t_n + (1.0 - alpha) * i_n,
                retriever=label,
            ))
        fused.sort(key=lambda h: -h.fused)
        return fused[:k]

    # ----------------------------------------------- parallel modalities

    def parallel_modalities(self, query: str, k_papers: int = 10, k_images: int = 10,
                            rerank: bool = True) -> tuple[
                                list[tuple[Document, float, str]],
                                list[tuple[NIHImage, float]],
                            ]:
        """Return (papers, images) for the dashboard view."""
        papers = self.text.retrieve(query, k=k_papers, rerank=rerank)
        if self.images is not None and k_images > 0:
            images = self.images.retrieve(query, k=k_images)
        else:
            images = []
        return papers, images
