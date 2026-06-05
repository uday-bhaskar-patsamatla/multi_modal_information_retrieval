"""CLIP-encoded figure captions from PMC papers.

Powers **true multimodal fusion**: each PMC paper has zero or more figure
captions; we encode them with CLIP and aggregate to a per-paper image-side
score. That score is then linearly combined with the BM25/SBERT text score so a
single document carries both modalities, instead of returning two unrelated
result lists side by side.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import settings
from ..exceptions import IndexNotBuiltError
from ..logging_config import get_logger
from ..models import clip
from .vector_store import FAISSStore, VectorStore, make_store

log = get_logger(__name__)


@dataclass(slots=True)
class CaptionIndex:
    """CLIP captions: encoded with the same model that encodes query text.

    The id at insert time is `<pmcid>::<fig_idx>` so we can look up which paper
    each top-k caption belongs to.
    """

    store: VectorStore

    def search(self, query: str, k: int = 20) -> list[tuple[str, int, float]]:
        """Top-k (pmcid, fig_idx, score) for the query."""
        q = clip().encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        out: list[tuple[str, int, float]] = []
        for hit in self.store.search(q, k):
            try:
                pmcid, idx = hit.id.split("::")
                out.append((pmcid, int(idx), hit.score))
            except (ValueError, AttributeError):
                continue
        return out

    def best_score_per_doc(self, query: str, candidate_pmcids: set[str],
                           pool: int = 200) -> dict[str, float]:
        """For each pmcid in `candidate_pmcids`, return the highest caption score.

        Pool size controls how many captions we sweep — increase if results
        are sparse across the candidate set.
        """
        scores: dict[str, float] = {}
        for pmcid, _idx, s in self.search(query, k=pool):
            if pmcid not in candidate_pmcids:
                continue
            scores[pmcid] = max(scores.get(pmcid, -1e9), s)
        return scores

    # -------------------------------------------------------------- build

    @classmethod
    def build(cls, doc_captions: list[tuple[str, int, str]], cache_dir: Path,
              batch_size: int = 32) -> "CaptionIndex":
        """Encode `(pmcid, fig_idx, caption_text)` triples with CLIP."""
        if not doc_captions:
            log.warning("No captions to index — caption-fusion will be a no-op")
        log.info("Encoding %d figure captions with CLIP", len(doc_captions))
        texts = [c for _, _, c in doc_captions]
        ids = [f"{p}::{i}" for p, i, _ in doc_captions]
        t0 = time.time()
        emb = clip().encode(
            texts, batch_size=batch_size, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype("float32")
        log.info("Caption encode in %.1fs", time.time() - t0)
        store = FAISSStore(name="captions", embeddings=emb, ids=ids)
        store.save(cache_dir, prefix="clip_caption")
        return cls(store=store)

    @classmethod
    def load(cls, cache_dir: Path) -> "CaptionIndex":
        store = make_store(
            prefix="clip_caption",
            name="captions",
            qdrant_collection=settings.qdrant_collection_captions,
            cache_dir=cache_dir,
        )
        if not store.is_ready():
            raise IndexNotBuiltError("Caption store is empty")
        return cls(store=store)
