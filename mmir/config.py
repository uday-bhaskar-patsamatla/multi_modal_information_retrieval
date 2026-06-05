"""Configuration via environment variables + sensible defaults.

Everything that varies between dev / staging / prod lives here. Override any
field by setting `MMIR_<UPPER_FIELD>` (or a `.env` file at the project root).

Production knobs introduced in this revision:
- Vector store backend (FAISS local vs Qdrant)
- Redis cache (with graceful no-op fallback)
- Telemetry — Prometheus on/off + namespace
- LLM (Anthropic) credentials for the RAG endpoint
- Fusion calibration mode (minmax / zscore)
- Domain-specific model swap-in points
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class VectorStoreBackend(str, Enum):
    FAISS = "faiss"
    QDRANT = "qdrant"


class NormalizationMode(str, Enum):
    """How `multimodal` reconciles scores from heterogeneous retrievers."""

    NONE = "none"
    MINMAX = "minmax"      # batch-level — fast but distorts when query is bad
    ZSCORE = "zscore"      # corpus-level mean/std — more stable
    PLATT = "platt"        # logistic regression on a held-out set


class Settings(BaseSettings):
    """All configuration. Override via env vars prefixed `MMIR_`."""

    model_config = SettingsConfigDict(env_prefix="MMIR_", env_file=".env", extra="ignore")

    # ------------------------------------------------------------------ paths
    project_root: Path = Field(default_factory=lambda: Path.cwd())
    data_dir: Path = Field(default_factory=lambda: Path.cwd() / "data")
    cache_dir: Path = Field(default_factory=lambda: Path.cwd() / "data" / "cache")
    pmc_dirs: tuple[Path, ...] = Field(
        default_factory=lambda: (
            Path.cwd() / "pmc_data" / "PMC000xxxxxx",
            Path.cwd() / "pmc_data" / "PMC001xxxxxx",
        )
    )
    nih_root: Path = Field(default_factory=lambda: Path.cwd() / "nih_data")
    nih_image_folders: tuple[str, ...] = (
        "images_001", "images_002", "images_003", "images_004",
    )

    # ------------------------------------------------------------------ models
    sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    clip_model: str = "clip-ViT-B-32"
    # Domain-specific upgrades (swap when ready — keep defaults general for
    # baseline reproducibility). Set MMIR_USE_DOMAIN_MODELS=true to pick these up
    # in place of the generic models above.
    #
    # All three are real, loadable models:
    # - S-PubMedBERT-MS-MARCO is sentence-transformers compatible (HF hub).
    # - BiomedCLIP needs `open_clip_torch` (we wrap it with the SBERT interface
    #   in mmir.models.BiomedCLIPWrapper).
    # - MedCPT-Cross-Encoder is HF / sentence-transformers compatible.
    use_domain_models: bool = False
    domain_text_model: str = "pritamdeka/S-PubMedBert-MS-MARCO"
    domain_clip_model: str = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    domain_cross_encoder_model: str = "ncbi/MedCPT-Cross-Encoder"
    device: str = "cpu"

    # ---------------------------------------------------------- retrieval params
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rerank_candidates: int = 50
    text_topk: int = 10
    image_topk: int = 10
    fusion_alpha: float = 0.5
    normalization: NormalizationMode = NormalizationMode.ZSCORE
    # Maximum number of figure captions to consider per paper when computing
    # the per-document image score for true multimodal fusion.
    caption_top_per_doc: int = 4

    # ----------------------------------------------------------- vector store
    vector_store: VectorStoreBackend = VectorStoreBackend.FAISS
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection_text: str = "mmir_text"
    qdrant_collection_images: str = "mmir_images"
    qdrant_collection_captions: str = "mmir_captions"

    # ----------------------------------------------------------- caching layer
    redis_url: str | None = None     # e.g. redis://localhost:6379/0; None disables
    cache_ttl_seconds: int = 60 * 60 * 6     # 6h
    cache_namespace: str = "mmir"

    # --------------------------------------------------------------- telemetry
    enable_metrics: bool = True
    metrics_namespace: str = "mmir"

    # ---------------------------------------------------------- RAG (Anthropic)
    anthropic_api_key: str | None = None
    rag_model: str = "claude-haiku-4-5"
    rag_max_tokens: int = 1024
    rag_temperature: float = 0.0

    # --------------------------------------------------------------------- API
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    # ------------------------------------------------------------ derived paths
    @property
    def nih_image_dirs(self) -> tuple[Path, ...]:
        return tuple(self.nih_root / name / "images" for name in self.nih_image_folders)

    @property
    def nih_metadata_csv(self) -> Path:
        return self.nih_root / "Data_Entry_2017.csv"

    @property
    def effective_sbert_model(self) -> str:
        return self.domain_text_model if self.use_domain_models else self.sbert_model

    @property
    def effective_clip_model(self) -> str:
        return self.domain_clip_model if self.use_domain_models else self.clip_model

    @property
    def effective_cross_encoder_model(self) -> str:
        return (self.domain_cross_encoder_model
                if self.use_domain_models else self.cross_encoder_model)


settings = Settings()
