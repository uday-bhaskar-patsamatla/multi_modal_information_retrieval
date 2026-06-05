"""Pydantic schemas for the public API.

These models are the contract between the service layer (`mmir.service`) and
every transport (FastAPI, CLI, UI). They're also what shows up in the OpenAPI
docs, so they need to stay stable.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- enums


class SearchMode(str, Enum):
    """How to combine modalities and rerank."""

    TEXT = "text"               # BM25 → optional cross-encoder rerank
    DENSE = "dense"             # SBERT only
    IMAGE = "image"             # CLIP cross-modal only
    HYBRID = "hybrid"           # text (BM25→CE) + image (CLIP), parallel modalities
    FUSED = "fused"             # per-document late fusion (text + caption-CLIP)


# ---------------------------------------------------------------- domain types


class Figure(BaseModel):
    fig_id: str = ""
    caption: str = ""


class PaperHit(BaseModel):
    pmcid: str
    title: str
    abstract: str = ""
    journal: str = ""
    year: str = ""
    score: float
    retriever: str = Field(description="Which retriever produced this score")
    # Set when this hit came out of FUSED mode.
    text_score: float | None = None
    image_score: float | None = None


class ImageHit(BaseModel):
    filename: str
    path: str
    score: float
    labels: list[str] = Field(default_factory=list, description="NIH ground-truth findings")


# -------------------------------------------------------------- requests/responses


class SearchResult(BaseModel):
    query: str
    mode: SearchMode
    papers: list[PaperHit] = Field(default_factory=list)
    images: list[ImageHit] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    # Populated when the result was served from cache rather than recomputed.
    cache_hit: bool = False


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=512)
    k_papers: int = Field(default=10, ge=1, le=100)
    k_images: int = Field(default=10, ge=0, le=100)
    mode: SearchMode = SearchMode.HYBRID
    rerank: bool = True
    alpha: float | None = Field(default=None, ge=0.0, le=1.0,
                                description="Text↔image fusion weight; None = use config default")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = "ok"
    indexes_loaded: dict[str, bool] = Field(default_factory=dict)
    n_papers: int = 0
    n_images: int = 0
    n_captions: int = 0
    version: str = ""
    vector_store: str = "faiss"
    cache: str = "lru"
    rag_enabled: bool = False


# ---------------------------------------------------------------- RAG schema


class RAGCitation(BaseModel):
    kind: Literal["paper", "image"]
    id: str                      # PMCID for papers, filename for images
    title: str                   # title for papers, "|".join(labels) for images


class RAGRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1024)
    k_papers: int = Field(default=5, ge=1, le=10)
    k_images: int = Field(default=3, ge=0, le=5)
    rerank: bool = True
    include_images: bool = Field(default=True,
                                 description="Whether to attach images to the LLM call.")


class RAGResponse(BaseModel):
    query: str
    answer: str
    citations: list[RAGCitation] = Field(default_factory=list)
    model: str
