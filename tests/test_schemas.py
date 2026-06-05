"""Schema contracts are stable — these are part of the public API."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mmir.schemas import (
    ImageHit,
    PaperHit,
    SearchMode,
    SearchRequest,
    SearchResult,
)


def test_search_request_defaults():
    r = SearchRequest(query="pneumonia")
    assert r.mode == SearchMode.HYBRID
    assert r.rerank is True
    assert r.k_papers == 10
    assert r.k_images == 10


def test_search_request_validation_rejects_empty_query():
    with pytest.raises(ValidationError):
        SearchRequest(query="")


def test_search_request_clamps_k():
    with pytest.raises(ValidationError):
        SearchRequest(query="x", k_papers=0)
    with pytest.raises(ValidationError):
        SearchRequest(query="x", k_papers=1000)


def test_search_request_alpha_range():
    SearchRequest(query="x", alpha=0.0)
    SearchRequest(query="x", alpha=1.0)
    with pytest.raises(ValidationError):
        SearchRequest(query="x", alpha=-0.1)


def test_search_result_roundtrip():
    r = SearchResult(
        query="q",
        mode=SearchMode.HYBRID,
        papers=[PaperHit(pmcid="PMC1", title="t", score=1.0, retriever="BM25→CE")],
        images=[ImageHit(filename="x.png", path="/x.png", score=0.5, labels=["Pneumonia"])],
        timings_ms={"total_ms": 12.3},
    )
    j = r.model_dump_json()
    r2 = SearchResult.model_validate_json(j)
    assert r2.papers[0].pmcid == "PMC1"
    assert r2.images[0].labels == ["Pneumonia"]
