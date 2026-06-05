"""NIH Chest X-ray dataset — image paths + per-image finding labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from ..exceptions import CorpusNotFoundError
from ..logging_config import get_logger

log = get_logger(__name__)


@dataclass(slots=True, frozen=True)
class NIHImage:
    filename: str
    path: Path
    labels: frozenset[str]


def load_nih_index(image_dirs: Iterable[Path], metadata_csv: Path) -> dict[str, NIHImage]:
    """Build {filename → NIHImage} for every PNG under the given image dirs.

    Filenames are unique across the dataset; we use them as the cross-modal key.
    """
    image_dirs = list(image_dirs)
    if not metadata_csv.exists():
        raise CorpusNotFoundError(f"NIH metadata CSV missing: {metadata_csv}")

    log.info("Indexing NIH images from %d folder(s)", len(image_dirs))
    paths: dict[str, Path] = {}
    for d in image_dirs:
        if not d.exists():
            log.warning("NIH image folder missing, skipping: %s", d)
            continue
        for p in d.glob("*.png"):
            paths[p.name] = p
    log.info("Found %d NIH PNGs", len(paths))

    meta = pd.read_csv(metadata_csv, usecols=["Image Index", "Finding Labels"])
    meta = meta.rename(columns={"Image Index": "image", "Finding Labels": "labels_str"})

    out: dict[str, NIHImage] = {}
    for _, row in meta.iterrows():
        name = row["image"]
        path = paths.get(name)
        if path is None:
            continue
        labels = frozenset(s.strip() for s in str(row["labels_str"]).split("|") if s.strip())
        out[name] = NIHImage(filename=name, path=path, labels=labels)

    log.info("Indexed %d NIH images with labels", len(out))
    return out
