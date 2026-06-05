"""Cross-encoder re-ranker for the second stage."""

from __future__ import annotations

from dataclasses import dataclass

from ..corpus import Document
from ..models import cross_encoder


@dataclass(slots=True, frozen=True)
class CrossEncoderReranker:
    """Re-scores `(query, doc)` pairs jointly with the cross-encoder."""

    def rerank(self, query: str, docs: list[tuple[Document, float]],
               k: int = 10) -> list[tuple[Document, float]]:
        if not docs:
            return []
        pairs = [(query, f"{d.title}. {d.abstract}") for d, _ in docs]
        scores = cross_encoder().predict(pairs, show_progress_bar=False)
        ranked = sorted(zip([d for d, _ in docs], scores),
                        key=lambda x: -float(x[1]))
        return [(d, float(s)) for d, s in ranked[:k]]
