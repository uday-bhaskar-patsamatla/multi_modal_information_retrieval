"""Backend-agnostic vector store.

`FAISSStore` keeps everything in-process (the fastest path, ideal for a single
replica). `QdrantStore` talks to a remote Qdrant cluster for horizontal scale,
HNSW indexing, and metadata filtering. Both expose the same minimal interface
so the retrieval code never has to know which one it's hitting.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import faiss
import numpy as np

from ..config import VectorStoreBackend, settings
from ..exceptions import IndexNotBuiltError
from ..logging_config import get_logger

log = get_logger(__name__)


@dataclass(slots=True, frozen=True)
class VectorHit:
    """A single retrieval result, modality-agnostic."""

    id: str                              # opaque id (PMC paper id, image filename, etc.)
    score: float                         # raw inner-product/cosine score
    payload: dict[str, Any] | None = None


# --------------------------------------------------------------- interface


class VectorStore(ABC):
    """Minimal interface. Implementations decide where the vectors live."""

    name: str

    @abstractmethod
    def search(self, query_vector: np.ndarray, k: int,
               filter: dict[str, Any] | None = None) -> list[VectorHit]:
        """Top-k nearest neighbours. `filter` is a metadata filter (where supported)."""

    @abstractmethod
    def count(self) -> int:
        ...

    @abstractmethod
    def is_ready(self) -> bool:
        ...


# ---------------------------------------------------------------- FAISS impl


class FAISSStore(VectorStore):
    """Flat IndexFlatIP — cosine search via L2-normalised vectors.

    Persists embeddings + id list to disk. Trades horizontal scale (single
    process / single GB of vectors) for sub-millisecond latency and zero
    network hops — perfect default for a development or single-replica
    deployment.
    """

    def __init__(self, name: str, embeddings: np.ndarray, ids: list[str],
                 payloads: list[dict[str, Any]] | None = None) -> None:
        self.name = name
        self.embeddings = embeddings.astype("float32", copy=False)
        self.ids = ids
        self.payloads = payloads or [{} for _ in ids]
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)

    def search(self, query_vector: np.ndarray, k: int,
               filter: dict[str, Any] | None = None) -> list[VectorHit]:
        if k <= 0:
            return []
        q = query_vector.astype("float32", copy=False)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        scores, idxs = self.index.search(q, min(k * 4 if filter else k, len(self.ids)))
        out: list[VectorHit] = []
        for i, s in zip(idxs[0], scores[0]):
            if i < 0:
                continue
            pid, payload = self.ids[i], self.payloads[i]
            if filter and not all(payload.get(k_) == v_ for k_, v_ in filter.items()):
                continue
            out.append(VectorHit(id=pid, score=float(s), payload=payload))
            if len(out) >= k:
                break
        return out

    def count(self) -> int:
        return self.index.ntotal

    def is_ready(self) -> bool:
        return self.count() > 0

    # ---- persistence ----------------------------------------------------

    def save(self, cache_dir: Path, prefix: str) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / f"{prefix}_embeddings.npy", self.embeddings)
        (cache_dir / f"{prefix}_ids.json").write_text(json.dumps(self.ids))
        if any(self.payloads):
            (cache_dir / f"{prefix}_payloads.json").write_text(json.dumps(self.payloads))

    @classmethod
    def load(cls, cache_dir: Path, prefix: str, name: str) -> "FAISSStore":
        emb_path = cache_dir / f"{prefix}_embeddings.npy"
        # Accept either `<prefix>_ids.json` (canonical) or `<prefix>_keys.json`
        # (legacy, what the notebook produced for the image index).
        for candidate in (f"{prefix}_ids.json", f"{prefix}_keys.json"):
            ids_path = cache_dir / candidate
            if ids_path.exists():
                break
        else:
            raise IndexNotBuiltError(
                f"FAISS cache missing for '{prefix}' in {cache_dir}. Run `mmir build`."
            )
        if not emb_path.exists():
            raise IndexNotBuiltError(
                f"FAISS embeddings missing for '{prefix}' in {cache_dir}. Run `mmir build`."
            )
        emb = np.load(emb_path)
        # Defensive: ensure cosine search by re-normalising if the cached embs
        # aren't unit-norm (the older notebook cached raw embeddings).
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        if not np.allclose(norms[:8], 1.0, atol=1e-2):
            emb = emb / (norms + 1e-12)
        ids = json.loads(ids_path.read_text())
        payloads_path = cache_dir / f"{prefix}_payloads.json"
        payloads = json.loads(payloads_path.read_text()) if payloads_path.exists() else None
        log.info("Loaded FAISS '%s': %d × %d", name, *emb.shape)
        return cls(name=name, embeddings=emb.astype("float32"), ids=ids, payloads=payloads)


# ---------------------------------------------------------------- Qdrant impl


class QdrantStore(VectorStore):
    """Qdrant-backed store. Lazy-imports qdrant_client so it stays optional.

    Use for multi-replica deployments where embeddings live in a managed
    service. Supports server-side metadata filtering and HNSW.
    """

    def __init__(self, name: str, collection: str) -> None:
        from qdrant_client import QdrantClient  # local import — optional dep

        self.name = name
        self.collection = collection
        self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        try:
            info = self.client.get_collection(collection)
            self._size = info.points_count or 0
        except Exception:  # noqa: BLE001 — collection may not exist yet
            self._size = 0

    def search(self, query_vector: np.ndarray, k: int,
               filter: dict[str, Any] | None = None) -> list[VectorHit]:
        if k <= 0 or not self._size:
            return []
        from qdrant_client.http import models as qm

        flt = None
        if filter:
            flt = qm.Filter(must=[
                qm.FieldCondition(key=k_, match=qm.MatchValue(value=v_))
                for k_, v_ in filter.items()
            ])
        result = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector.tolist() if hasattr(query_vector, "tolist") else list(query_vector),
            limit=k,
            query_filter=flt,
        )
        return [VectorHit(id=str(p.id), score=float(p.score), payload=p.payload or {})
                for p in result]

    def count(self) -> int:
        return self._size

    def is_ready(self) -> bool:
        return self._size > 0

    # ---- upsert helpers used by build.py --------------------------------

    def upsert(self, ids: list[str], vectors: np.ndarray,
               payloads: Iterable[dict[str, Any]] | None = None) -> None:
        """Push a batch of vectors. Creates the collection if it doesn't exist."""
        from qdrant_client.http import models as qm

        dim = vectors.shape[1]
        try:
            self.client.get_collection(self.collection)
        except Exception:  # noqa: BLE001
            self.client.recreate_collection(
                collection_name=self.collection,
                vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
            )
        pls = list(payloads) if payloads else [{} for _ in ids]
        points = [
            qm.PointStruct(id=i, vector=v.tolist(), payload=p)
            for i, (v, p) in enumerate(zip(vectors, pls))
        ]
        # Map the supplied ids into the payload so Qdrant's auto-int ids don't
        # leak into the public API.
        for ptid, point_id in zip(ids, points):
            point_id.payload = {**(point_id.payload or {}), "_external_id": ptid}
        self.client.upsert(collection_name=self.collection, points=points)
        self._size = self.client.get_collection(self.collection).points_count or len(ids)
        log.info("Qdrant upsert: %s (%d points)", self.collection, self._size)


# --------------------------------------------------------------- factory


def make_store(prefix: str, *, name: str, qdrant_collection: str,
               cache_dir: Path | None = None) -> VectorStore:
    """Build the configured backend, loading from disk for FAISS."""
    backend = settings.vector_store
    if backend == VectorStoreBackend.QDRANT:
        return QdrantStore(name=name, collection=qdrant_collection)
    if cache_dir is None:
        raise IndexNotBuiltError(f"cache_dir required for FAISS backend ({name})")
    return FAISSStore.load(cache_dir, prefix=prefix, name=name)
