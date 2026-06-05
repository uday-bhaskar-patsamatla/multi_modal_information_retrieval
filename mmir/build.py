"""One-shot index builder. Run with: `python -m mmir.build [flags]`.

Stages (each is idempotent — skipped when its cached artefact exists):
  1. Ingest PMC XMLs → corpus.jsonl
  2. BM25 (rank_bm25) → bm25.pkl
  3. SBERT embeddings → sbert_embeddings.npy
  4. CLIP image embeddings → clip_image_embeddings.npy
  5. CLIP figure-caption embeddings → clip_caption_embeddings.npy
  6. Z-score calibration stats → calibration.json
  7. (Optional) Push to Qdrant when MMIR_VECTOR_STORE=qdrant
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import _runtime  # noqa: F401  — pin env vars before any heavy import

from .config import VectorStoreBackend, settings
from .corpus import Document, ingest_pmc_corpus, load_corpus, load_nih_index
from .indexes import CaptionIndex, DenseIndex, ImageIndex, SparseIndex
from .indexes.vector_store import FAISSStore, QdrantStore
from .logging_config import configure_logging, get_logger
from .preprocessing import Preprocessor
from .retrieval.normalization import CalibrationRegistry, ZScoreParams

log = get_logger(__name__)


def _ensure_corpus() -> Path:
    out = settings.cache_dir / "corpus.jsonl"
    if out.exists():
        log.info("corpus.jsonl already exists, skipping ingest")
        return out
    ingest_pmc_corpus(settings.pmc_dirs, out_jsonl=out)
    return out


def _ensure_sparse(docs: list[Document], preproc: Preprocessor) -> None:
    bm25_path = settings.cache_dir / "bm25.pkl"
    if bm25_path.exists():
        log.info("BM25 cache exists, skipping")
        return
    doc_ids = [d.pmcid for d in docs]
    texts = [f"{d.title}. {d.abstract}" for d in docs]
    SparseIndex.build(doc_ids, texts, preproc, cache_dir=settings.cache_dir,
                      k1=settings.bm25_k1, b=settings.bm25_b)


def _ensure_dense(docs: list[Document]) -> None:
    if (settings.cache_dir / "sbert_embeddings.npy").exists():
        log.info("SBERT embeddings exist, skipping")
        return
    doc_ids = [d.pmcid for d in docs]
    texts = [f"{d.title}. {d.abstract}" for d in docs]
    DenseIndex.build(doc_ids, texts, cache_dir=settings.cache_dir)


def _ensure_image_index() -> None:
    if (settings.cache_dir / "clip_image_embeddings.npy").exists():
        log.info("CLIP image embeddings exist, skipping")
        return
    nih = load_nih_index(settings.nih_image_dirs, settings.nih_metadata_csv)
    ImageIndex.build([img.path for img in nih.values()], cache_dir=settings.cache_dir)


def _ensure_caption_index(docs: list[Document]) -> None:
    if (settings.cache_dir / "clip_caption_embeddings.npy").exists():
        log.info("Caption embeddings exist, skipping")
        return
    # Cap captions per doc + length for parity with the notebook.
    cap_per = settings.caption_top_per_doc
    triples: list[tuple[str, int, str]] = []
    for d in docs:
        kept = 0
        for fi, fig in enumerate(d.figures):
            if kept >= cap_per:
                break
            cap = (fig.caption or "").strip()
            if cap and len(cap) > 10:
                triples.append((d.pmcid, fi, cap[:250]))
                kept += 1
    log.info("Caption corpus: %d captions across %d papers",
             len(triples), len({t[0] for t in triples}))
    CaptionIndex.build(triples, cache_dir=settings.cache_dir)


def _ensure_calibration() -> None:
    """Fit Z-score parameters from the cached corpus and persist them."""
    import json
    import numpy as np

    cache_dir = settings.cache_dir
    if (cache_dir / "calibration.json").exists():
        log.info("calibration.json exists, skipping")
        return
    registry = CalibrationRegistry(cache_dir)
    # For each modality we use the diagonal of a small "self-similarity" sample
    # as a proxy for the expected score distribution at retrieval time.
    sbert_path = cache_dir / "sbert_embeddings.npy"
    if sbert_path.exists():
        emb = np.load(sbert_path)
        scores = (emb[:2000] @ emb[:2000].T)[np.triu_indices(min(2000, emb.shape[0]), k=1)]
        registry.save_zscore("BM25", ZScoreParams.from_scores(scores))
        registry.save_zscore("Dense", ZScoreParams.from_scores(scores))
        registry.save_zscore("BM25→CE", ZScoreParams.from_scores(scores))
        registry.save_zscore("Dense→CE", ZScoreParams.from_scores(scores))
    cap_path = cache_dir / "clip_caption_embeddings.npy"
    if cap_path.exists():
        emb = np.load(cap_path)
        n = min(2000, emb.shape[0])
        scores = (emb[:n] @ emb[:n].T)[np.triu_indices(n, k=1)]
        registry.save_zscore("clip_caption", ZScoreParams.from_scores(scores))
    log.info("Wrote calibration.json")


def _push_to_qdrant(docs: list[Document]) -> None:
    """Replicate the FAISS caches to a Qdrant collection."""
    import json
    import numpy as np

    cache_dir = settings.cache_dir
    log.info("Pushing FAISS caches to Qdrant @ %s", settings.qdrant_url)

    # Dense (papers)
    if (cache_dir / "sbert_embeddings.npy").exists():
        emb = np.load(cache_dir / "sbert_embeddings.npy")
        ids = json.loads((cache_dir / "sbert_ids.json").read_text())
        QdrantStore(name="dense", collection=settings.qdrant_collection_text).upsert(
            ids, emb,
            payloads=[{"pmcid": pid,
                       "title": docs_by_id.get(pid, Document(pmcid=pid, title="")).title}
                      for pid in ids]
            if (docs_by_id := {d.pmcid: d for d in docs})
            else None,
        )
    # Images
    if (cache_dir / "clip_image_embeddings.npy").exists():
        emb = np.load(cache_dir / "clip_image_embeddings.npy")
        keys_path = cache_dir / "clip_image_keys.json"
        if not keys_path.exists():
            keys_path = cache_dir / "clip_image_ids.json"
        keys = json.loads(keys_path.read_text())
        QdrantStore(name="image", collection=settings.qdrant_collection_images).upsert(
            keys, emb,
            payloads=[{"filename": k} for k in keys],
        )
    # Captions
    if (cache_dir / "clip_caption_embeddings.npy").exists():
        emb = np.load(cache_dir / "clip_caption_embeddings.npy")
        keys_path = cache_dir / "clip_caption_keys.json"
        if not keys_path.exists():
            keys_path = cache_dir / "clip_caption_ids.json"
        keys = json.loads(keys_path.read_text())
        QdrantStore(name="captions", collection=settings.qdrant_collection_captions).upsert(
            keys, emb,
            payloads=[{"key": k} for k in keys],
        )


def _wipe_vectors(scope: str) -> None:
    """Selectively delete cache artefacts so the next build re-encodes them.

    `scope` is one of:
      - "embeddings" — wipe SBERT + CLIP image + CLIP caption (use when swapping models)
      - "all"        — wipe everything except corpus.jsonl
    """
    cache = settings.cache_dir
    targets = []
    embedding_files = [
        "sbert_embeddings.npy", "sbert_ids.json",
        "clip_image_embeddings.npy", "clip_image_keys.json",
        "clip_image_ids.json",
        "clip_caption_embeddings.npy", "clip_caption_keys.json",
        "clip_caption_ids.json",
        "calibration.json",
    ]
    sparse_files = ["bm25.pkl", "tokens.pkl", "indexes.pkl",
                    "tfidf.pkl", "doc_ids.pkl"]
    if scope == "embeddings":
        targets = embedding_files
    elif scope == "all":
        targets = embedding_files + sparse_files
    for name in targets:
        p = cache / name
        if p.exists():
            log.info("Wiping %s", p)
            p.unlink()


def build(skip_images: bool = False, skip_captions: bool = False,
          skip_calibration: bool = False, push_qdrant: bool = False,
          force: str | None = None) -> None:
    """Idempotent index build.

    `force` triggers a selective wipe before re-encoding:
      - "embeddings": rebuild dense / image / caption (use when swapping models)
      - "all":        rebuild every artefact except the ingested corpus
    """
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    if force:
        _wipe_vectors(force)

    corpus_path = _ensure_corpus()
    docs = load_corpus(corpus_path)
    preproc = Preprocessor()
    _ensure_sparse(docs, preproc)
    _ensure_dense(docs)
    if not skip_images:
        _ensure_image_index()
    if not skip_captions:
        _ensure_caption_index(docs)
    if not skip_calibration:
        _ensure_calibration()
    if push_qdrant or settings.vector_store == VectorStoreBackend.QDRANT:
        _push_to_qdrant(docs)
    log.info("Build complete. Cache at %s", settings.cache_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build all MMIR indexes from raw corpora.")
    ap.add_argument("--skip-images", action="store_true",
                    help="Skip CLIP image encoding (~10 min on CPU).")
    ap.add_argument("--skip-captions", action="store_true",
                    help="Skip CLIP figure-caption encoding.")
    ap.add_argument("--skip-calibration", action="store_true",
                    help="Skip Z-score calibration fit.")
    ap.add_argument("--push-qdrant", action="store_true",
                    help="Push FAISS caches to Qdrant after building.")
    ap.add_argument("--force", choices=["embeddings", "all"], default=None,
                    help="Selectively wipe before rebuilding. Use 'embeddings' "
                         "when switching MMIR_USE_DOMAIN_MODELS so SBERT / CLIP "
                         "caches get re-encoded with the new model.")
    args = ap.parse_args()
    configure_logging()
    build(skip_images=args.skip_images, skip_captions=args.skip_captions,
          skip_calibration=args.skip_calibration, push_qdrant=args.push_qdrant,
          force=args.force)


if __name__ == "__main__":
    main()
