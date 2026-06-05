"""Model loader dispatch — verify config switches actually change the model name.

We don't load the model weights in unit tests (that's ~1GB of network traffic
and minutes of CPU). The integration test in `mmir models --load` covers the
load path end-to-end.
"""

from __future__ import annotations

import pytest

from mmir.config import settings
from mmir.models import _is_biomedclip, effective_models


def test_effective_models_default_is_generic():
    original = settings.use_domain_models
    try:
        settings.use_domain_models = False
        info = effective_models()
        assert info["sbert"] == "sentence-transformers/all-MiniLM-L6-v2"
        assert info["cross_encoder"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert info["clip"] == "clip-ViT-B-32"
    finally:
        settings.use_domain_models = original


def test_effective_models_switches_to_domain():
    original = settings.use_domain_models
    try:
        settings.use_domain_models = True
        info = effective_models()
        assert "pubmedbert" in info["sbert"].lower() or "pubmed" in info["sbert"].lower()
        assert "medcpt" in info["cross_encoder"].lower() or info["cross_encoder"] != \
               "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert "biomedclip" in info["clip"].lower()
    finally:
        settings.use_domain_models = original


@pytest.mark.parametrize(
    "name,expected",
    [
        ("clip-ViT-B-32", False),
        ("openai/clip-vit-base-patch32", False),
        ("microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", True),
        ("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", True),
    ],
)
def test_biomedclip_dispatch(name: str, expected: bool):
    assert _is_biomedclip(name) is expected


def test_wrapper_module_importable_without_weights():
    """The BiomedCLIPWrapper class must be importable without loading models."""
    from mmir.domain_clip import BiomedCLIPWrapper

    assert hasattr(BiomedCLIPWrapper, "encode")
    assert hasattr(BiomedCLIPWrapper, "get_sentence_embedding_dimension")
