"""Lazy singletons for the heavy models.

Three model loaders — SBERT, CrossEncoder, CLIP — each cached behind
`@lru_cache`. The loader is decoupled from the choice of model: every loader
picks a *generic* default or a *medical-domain* model based on
`settings.use_domain_models`.

| Loader            | Generic (default)                                     | Medical (domain)                                            |
|-------------------|-------------------------------------------------------|-------------------------------------------------------------|
| `sbert()`         | `sentence-transformers/all-MiniLM-L6-v2`              | `pritamdeka/S-PubMedBert-MS-MARCO`                          |
| `cross_encoder()` | `cross-encoder/ms-marco-MiniLM-L-6-v2`                | `ncbi/MedCPT-Cross-Encoder`                                 |
| `clip()`          | `clip-ViT-B-32` (sentence-transformers)               | BiomedCLIP via `open_clip` (see `mmir.domain_clip`)         |

The CLIP loader is the tricky one — BiomedCLIP ships through the `open_clip`
library, not `sentence_transformers`. We dispatch on the model name: anything
prefixed `microsoft/BiomedCLIP` (or `hf-hub:`) routes through the
`BiomedCLIPWrapper`, which exposes the same `.encode()` surface so the rest
of the package doesn't care which one is loaded.

All loaders fall back to the generic model when the domain weights are
unavailable, so a misconfiguration doesn't take the service down.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from .config import settings
from .logging_config import get_logger

log = get_logger(__name__)


# Match mmir._runtime — single-threaded BLAS so SBERT.encode doesn't deadlock
# against FAISS's OpenMP runtime on macOS.
torch.set_num_threads(1)


def _is_biomedclip(name: str) -> bool:
    return ("biomedclip" in name.lower()) or name.startswith("hf-hub:")


@lru_cache(maxsize=1)
def sbert() -> SentenceTransformer:
    name = settings.effective_sbert_model
    log.info("Loading SBERT: %s", name)
    try:
        return SentenceTransformer(name, device=settings.device)
    except Exception as e:  # noqa: BLE001
        if settings.use_domain_models and name != settings.sbert_model:
            log.warning("Domain SBERT (%s) failed (%s) — falling back to %s",
                        name, e, settings.sbert_model)
            return SentenceTransformer(settings.sbert_model, device=settings.device)
        raise


@lru_cache(maxsize=1)
def cross_encoder() -> CrossEncoder:
    name = settings.effective_cross_encoder_model
    log.info("Loading cross-encoder: %s", name)
    try:
        return CrossEncoder(name, device=settings.device)
    except Exception as e:  # noqa: BLE001
        if settings.use_domain_models and name != settings.cross_encoder_model:
            log.warning("Domain cross-encoder (%s) failed (%s) — falling back to %s",
                        name, e, settings.cross_encoder_model)
            return CrossEncoder(settings.cross_encoder_model, device=settings.device)
        raise


@lru_cache(maxsize=1)
def clip():
    """Returns either a `SentenceTransformer` (generic CLIP) or a `BiomedCLIPWrapper`.

    Both expose the same `.encode(items, batch_size, normalize_embeddings, …)` so
    the indexes don't have to branch.
    """
    name = settings.effective_clip_model

    if _is_biomedclip(name):
        log.info("Loading BiomedCLIP: %s", name)
        try:
            from .domain_clip import BiomedCLIPWrapper
            return BiomedCLIPWrapper(name, device=settings.device)
        except Exception as e:  # noqa: BLE001
            log.warning("BiomedCLIP (%s) failed (%s) — falling back to %s",
                        name, e, settings.clip_model)
            name = settings.clip_model
    else:
        log.info("Loading CLIP: %s", name)

    try:
        return SentenceTransformer(name, device=settings.device)
    except Exception as e:  # noqa: BLE001
        if settings.use_domain_models and name != settings.clip_model:
            log.warning("CLIP (%s) failed (%s) — falling back to %s",
                        name, e, settings.clip_model)
            return SentenceTransformer(settings.clip_model, device=settings.device)
        raise


def warm_all() -> None:
    """Pre-load the model trio. Called at process startup so the first request
    isn't blocked behind ~3GB of model weights."""
    sbert()
    cross_encoder()
    clip()


# Convenience for ops scripts that want to know which models will actually be used.
def effective_models() -> dict[str, str]:
    return {
        "sbert": settings.effective_sbert_model,
        "cross_encoder": settings.effective_cross_encoder_model,
        "clip": settings.effective_clip_model,
    }
