"""Cross-modal text → image retrieval via CLIP."""

from __future__ import annotations

from dataclasses import dataclass

from ..corpus import NIHImage
from ..indexes import ImageIndex
from ..logging_config import get_logger

log = get_logger(__name__)


@dataclass(slots=True)
class ImageRetriever:
    index: ImageIndex
    image_lookup: dict[str, NIHImage]

    def retrieve(self, query: str, k: int = 10) -> list[tuple[NIHImage, float]]:
        out: list[tuple[NIHImage, float]] = []
        for filename, score in self.index.search(query, k):
            img = self.image_lookup.get(filename)
            if img is not None:
                out.append((img, score))
        return out
