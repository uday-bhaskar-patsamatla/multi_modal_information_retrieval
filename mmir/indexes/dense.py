"""SBERT dense index over the PMC corpus, routed through the VectorStore."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import settings
from ..exceptions import IndexNotBuiltError
from ..logging_config import get_logger
from ..models import sbert
from .vector_store import FAISSStore, VectorStore, make_store

log = get_logger(__name__)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)).astype("float32")


@dataclass(slots=True)
class DenseIndex:
    """SBERT dense retrieval over `title + abstract`."""

    store: VectorStore

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        q = sbert().encode([query], convert_to_numpy=True).astype("float32")
        q = _l2_normalize(q)
        return [(h.id, h.score) for h in self.store.search(q, k)]

    @classmethod
    def build(cls, doc_ids: list[str], texts: list[str], cache_dir: Path,
              batch_size: int = 32) -> "DenseIndex":
        log.info("Encoding %d docs with SBERT", len(texts))
        t0 = time.time()
        raw = sbert().encode(
            texts, batch_size=batch_size, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=False,
        ).astype("float32")
        log.info("SBERT encode finished in %.1fs", time.time() - t0)
        emb = _l2_normalize(raw)
        store = FAISSStore(name="dense", embeddings=emb, ids=doc_ids)
        store.save(cache_dir, prefix="sbert")
        return cls(store=store)

    @classmethod
    def load(cls, cache_dir: Path) -> "DenseIndex":
        store = make_store(
            prefix="sbert",
            name="dense",
            qdrant_collection=settings.qdrant_collection_text,
            cache_dir=cache_dir,
        )
        if not store.is_ready():
            raise IndexNotBuiltError("Dense store is empty")
        return cls(store=store)
