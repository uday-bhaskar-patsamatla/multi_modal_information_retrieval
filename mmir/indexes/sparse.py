"""BM25 over the PMC corpus. Production retrieval keeps only BM25 — TF-IDF
and the inverted/positional indexes from the assignment notebook are useful
teaching artefacts but BM25 wins on every metric in the bake-off, so the
application ships with BM25 only.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from ..exceptions import IndexNotBuiltError
from ..logging_config import get_logger
from ..preprocessing import Preprocessor

log = get_logger(__name__)


@dataclass(slots=True)
class SparseIndex:
    """BM25 over `title + abstract`, keyed by PMC ID."""

    doc_ids: list[str]
    bm25: BM25Okapi
    preprocessor: Preprocessor

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        tokens = self.preprocessor.tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        if k >= len(scores):
            top = np.argsort(-scores)[:k]
        else:
            top = np.argpartition(-scores, k)[:k]
            top = top[np.argsort(-scores[top])]
        return [(self.doc_ids[i], float(scores[i])) for i in top]

    # ---- persistence -------------------------------------------------------

    @classmethod
    def build(cls, doc_ids: list[str], texts: list[str], preprocessor: Preprocessor,
              cache_dir: Path, k1: float = 1.5, b: float = 0.75) -> "SparseIndex":
        log.info("Tokenizing %d docs", len(texts))
        t0 = time.time()
        tokens_per_doc = [preprocessor.tokenize(t) for t in texts]
        log.info("Tokenized in %.0fs", time.time() - t0)

        t0 = time.time()
        bm25 = BM25Okapi(tokens_per_doc, k1=k1, b=b)
        log.info("Built BM25 in %.0fs", time.time() - t0)

        idx = cls(doc_ids=doc_ids, bm25=bm25, preprocessor=preprocessor)
        idx.save(cache_dir)
        return idx

    def save(self, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with (cache_dir / "bm25.pkl").open("wb") as f:
            pickle.dump(self.bm25, f)
        with (cache_dir / "doc_ids.pkl").open("wb") as f:
            pickle.dump(self.doc_ids, f)

    @classmethod
    def load(cls, cache_dir: Path, preprocessor: Preprocessor) -> "SparseIndex":
        bm25_path = cache_dir / "bm25.pkl"
        if not bm25_path.exists():
            raise IndexNotBuiltError(f"BM25 cache missing: {bm25_path}. Run `mmir build`.")

        # Prefer the new doc_ids.pkl; fall back to the notebook's tokens.pkl layout
        # so the app loads existing caches without a rebuild.
        ids_path = cache_dir / "doc_ids.pkl"
        if ids_path.exists():
            with ids_path.open("rb") as f:
                doc_ids = pickle.load(f)
        else:
            legacy = cache_dir / "tokens.pkl"
            if not legacy.exists():
                raise IndexNotBuiltError(f"Neither doc_ids.pkl nor tokens.pkl found in {cache_dir}")
            with legacy.open("rb") as f:
                doc_ids, _tokens = pickle.load(f)

        with bm25_path.open("rb") as f:
            bm25 = pickle.load(f)
        log.info("Loaded sparse index: %d docs", len(doc_ids))
        return cls(doc_ids=doc_ids, bm25=bm25, preprocessor=preprocessor)
