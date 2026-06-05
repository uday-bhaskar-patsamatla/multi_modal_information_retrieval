"""Retrieval pipelines."""

from .image import ImageRetriever
from .multimodal import FusedHit, MultimodalRetriever
from .normalization import CalibrationRegistry, PlattParams, ZScoreParams, normalize_batch
from .rag import RAGError, RAGSynthesizer, RAGUnavailable
from .reranker import CrossEncoderReranker
from .text import TextRetriever

__all__ = [
    "CalibrationRegistry",
    "CrossEncoderReranker",
    "FusedHit",
    "ImageRetriever",
    "MultimodalRetriever",
    "PlattParams",
    "RAGError",
    "RAGSynthesizer",
    "RAGUnavailable",
    "TextRetriever",
    "ZScoreParams",
    "normalize_batch",
]
