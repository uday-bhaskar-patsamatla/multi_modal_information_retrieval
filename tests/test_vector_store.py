"""FAISSStore + search semantics — keep the retrieval contract honest."""

from __future__ import annotations

import numpy as np

from mmir.indexes.vector_store import FAISSStore


def _make_store():
    vecs = np.eye(4, dtype="float32")    # one-hot vectors
    ids = ["a", "b", "c", "d"]
    payloads = [{"category": x} for x in ("medical", "medical", "tech", "tech")]
    return FAISSStore(name="test", embeddings=vecs, ids=ids, payloads=payloads)


def test_faiss_top_k_returns_self_first():
    store = _make_store()
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype="float32")
    hits = store.search(q, k=2)
    assert hits[0].id == "a"
    assert hits[0].score >= 0.99


def test_faiss_filter_by_payload():
    store = _make_store()
    q = np.array([0.5, 0.0, 0.5, 0.0], dtype="float32")  # tied between a and c
    hits = store.search(q, k=1, filter={"category": "tech"})
    assert hits[0].id == "c"


def test_faiss_count_and_ready():
    store = _make_store()
    assert store.count() == 4
    assert store.is_ready()
