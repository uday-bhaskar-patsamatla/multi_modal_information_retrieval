"""Two-stage text retrieval — BM25 candidates, optional cross-encoder rerank.

The notebook bake-off showed `BM25 → CE` as the best precision/MAP combo under
clean qrels (heuristic qrels overrate raw BM25 but the cross-encoder still
catches lexically-on-topic-but-semantically-off-target candidates).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..corpus import Document
from ..indexes import DenseIndex, SparseIndex
from ..logging_config import get_logger
from .reranker import CrossEncoderReranker

log = get_logger(__name__)


@dataclass(slots=True)
class TextRetriever:
    sparse: SparseIndex
    dense: DenseIndex | None
    reranker: CrossEncoderReranker
    doc_lookup: dict[str, Document]

    def retrieve(self, query: str, k: int = 10, candidates: int = 50,
                 rerank: bool = True, use_dense: bool = False) -> list[tuple[Document, float, str]]:
        """Return [(Document, score, retriever_label), ...] up to k results."""
        first_stage = self.dense if use_dense and self.dense is not None else self.sparse
        first_label = "Dense" if first_stage is self.dense else "BM25"
        hits = first_stage.search(query, candidates if rerank else k)

        # Resolve to Document objects (drop misses defensively — shouldn't happen).
        resolved: list[tuple[Document, float]] = []
        for pmcid, score in hits:
            doc = self.doc_lookup.get(pmcid)
            if doc is not None:
                resolved.append((doc, score))

        if not rerank:
            return [(d, s, first_label) for d, s in resolved[:k]]

        reranked = self.reranker.rerank(query, resolved, k=k)
        return [(d, s, f"{first_label}→CE") for d, s in reranked]
