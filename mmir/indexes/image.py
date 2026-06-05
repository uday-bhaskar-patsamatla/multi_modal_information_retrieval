"""CLIP cross-modal image index over NIH chest X-rays."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from ..config import settings
from ..exceptions import IndexNotBuiltError
from ..logging_config import get_logger
from ..models import clip
from .vector_store import FAISSStore, VectorStore, make_store

log = get_logger(__name__)


@dataclass(slots=True)
class ImageIndex:
    """Encoded chest X-rays keyed by PNG filename."""

    store: VectorStore

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        q = clip().encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        return [(h.id, h.score) for h in self.store.search(q, k)]

    @classmethod
    def build(cls, image_paths: Iterable[Path], cache_dir: Path,
              batch_size: int = 16) -> "ImageIndex":
        image_paths = list(image_paths)
        log.info("Encoding %d images with CLIP", len(image_paths))

        embeddings: list[np.ndarray] = []
        t0 = time.time()
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i:i + batch_size]
            imgs = [Image.open(p).convert("RGB") for p in batch]
            try:
                e = clip().encode(imgs, batch_size=batch_size, show_progress_bar=False,
                                  convert_to_numpy=True, normalize_embeddings=True)
            finally:
                for im in imgs:
                    im.close()
            embeddings.append(e.astype("float32"))
            done = min(i + batch_size, len(image_paths))
            if done % (batch_size * 100) == 0 or done == len(image_paths):
                rate = done / (time.time() - t0)
                log.info("  %d / %d (%.0f img/s)", done, len(image_paths), rate)

        emb = np.vstack(embeddings)
        filenames = [p.name for p in image_paths]
        store = FAISSStore(name="image", embeddings=emb, ids=filenames)
        store.save(cache_dir, prefix="clip_image")
        return cls(store=store)

    @classmethod
    def load(cls, cache_dir: Path) -> "ImageIndex":
        store = make_store(
            prefix="clip_image",
            name="image",
            qdrant_collection=settings.qdrant_collection_images,
            cache_dir=cache_dir,
        )
        if not store.is_ready():
            raise IndexNotBuiltError("Image store is empty")
        return cls(store=store)
