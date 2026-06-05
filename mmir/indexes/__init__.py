"""Persistent indexes — sparse (BM25), dense (SBERT), images (CLIP), captions (CLIP)."""

from .caption import CaptionIndex
from .dense import DenseIndex
from .image import ImageIndex
from .sparse import SparseIndex
from .vector_store import FAISSStore, QdrantStore, VectorHit, VectorStore

__all__ = [
    "CaptionIndex",
    "DenseIndex",
    "FAISSStore",
    "ImageIndex",
    "QdrantStore",
    "SparseIndex",
    "VectorHit",
    "VectorStore",
]
