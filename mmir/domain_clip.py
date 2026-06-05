"""BiomedCLIP wrapper that exposes the same `.encode()` surface as `SentenceTransformer`.

BiomedCLIP (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`) is
trained on PubMed figures and biomedical text — the medical-domain
counterpart to OpenAI CLIP. It ships through the `open_clip` library, not
`sentence_transformers`, so the existing index code (which calls
`.encode(items, …)`) needs an adapter.

The wrapper handles both text **and** PIL images in the same `.encode()`
call by inspecting the batch element type. The output is L2-normalised by
default so it drops straight into our FAISS / Qdrant indexes.

Activated when `MMIR_USE_DOMAIN_MODELS=true` and the configured
`domain_clip_model` doesn't load via `SentenceTransformer` directly.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from PIL import Image

from .logging_config import get_logger

log = get_logger(__name__)


class BiomedCLIPWrapper:
    """Adapter over `open_clip` that mimics `sentence_transformers.SentenceTransformer`.

    Public surface:
        encode(items, batch_size=32, show_progress_bar=False,
               convert_to_numpy=True, normalize_embeddings=True) -> np.ndarray
        get_sentence_embedding_dimension() -> int
    """

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        import open_clip  # local import — optional dep

        hf_ref = model_name if model_name.startswith("hf-hub:") else f"hf-hub:{model_name}"
        log.info("Loading BiomedCLIP (open_clip): %s", hf_ref)
        model, _, preprocess = open_clip.create_model_and_transforms(hf_ref)
        self.model = model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(hf_ref)
        self.preprocess = preprocess
        self.device = device
        # Tiny probe to learn the projection dimension.
        with self._inference_mode():
            tokens = self.tokenizer(["probe"])
            tokens = self._to_device(tokens)
            out = self.model.encode_text(tokens)
        self._dim = out.shape[-1]

    # ---------------------------------------------------------------- API

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(
        self,
        items: Sequence,
        batch_size: int = 32,
        show_progress_bar: bool = False,        # parity with SentenceTransformer signature
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        if not items:
            return np.zeros((0, self._dim), dtype="float32")

        # Decide per-batch whether to call encode_text or encode_image based on
        # the type of the first item. Mixed batches are not supported (the
        # caller batches by modality anyway).
        is_image = isinstance(items[0], Image.Image)

        out_chunks: list[np.ndarray] = []
        for i in range(0, len(items), batch_size):
            batch = items[i:i + batch_size]
            if is_image:
                emb = self._encode_image_batch(batch)
            else:
                emb = self._encode_text_batch(batch)

            if normalize_embeddings:
                norm = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
                emb = emb / norm
            out_chunks.append(emb.astype("float32"))

        out = np.vstack(out_chunks)
        return out if convert_to_numpy else out  # parity — we always return numpy

    # ---------------------------------------------------------------- internals

    def _encode_text_batch(self, batch: Iterable[str]) -> np.ndarray:
        tokens = self._to_device(self.tokenizer(list(batch)))
        with self._inference_mode():
            return self.model.encode_text(tokens).cpu().numpy()

    def _encode_image_batch(self, batch: Iterable[Image.Image]) -> np.ndarray:
        import torch

        tensors = torch.stack([self.preprocess(img.convert("RGB")) for img in batch])
        tensors = tensors.to(self.device)
        with self._inference_mode():
            return self.model.encode_image(tensors).cpu().numpy()

    def _to_device(self, tensors):
        try:
            return tensors.to(self.device)
        except AttributeError:
            return tensors

    @staticmethod
    def _inference_mode():
        import torch

        return torch.inference_mode()
