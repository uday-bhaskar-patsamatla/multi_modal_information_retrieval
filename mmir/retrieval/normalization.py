"""Score calibration — turn raw retriever scores into comparable [0, 1] values.

Why we ditched batch min-max
----------------------------
Min-max on the *current* result set distorts hard. If a query returns 10
all-bad docs with raw scores 0.10–0.12, min-max forces the top doc to 1.0 and
the user thinks it's a perfect match. Min-max also makes the top-k of two
queries non-comparable, which kills meaningful ranking across modalities.

The replacements
----------------
* **Z-score** uses pre-computed corpus statistics (mean / stddev) so the same
  raw score always lands at the same calibrated value. We then squash through
  a logistic so the output is bounded in [0, 1].
* **Platt scaling** is a logistic regression `σ(a · raw + b)` fit on a held-out
  set of `(raw_score, relevance_label)` pairs — the gold standard when you
  have labels. We persist the `(a, b)` per retriever and apply at query time.

All calibrators fall back gracefully: when stats / coefficients aren't on disk
yet, we return the raw score unchanged so the application keeps working until
calibration is run.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from ..config import NormalizationMode, settings
from ..logging_config import get_logger

log = get_logger(__name__)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------- Z-score


@dataclass(slots=True, frozen=True)
class ZScoreParams:
    mean: float
    std: float

    @classmethod
    def from_scores(cls, scores: Iterable[float]) -> "ZScoreParams":
        arr = np.asarray(list(scores), dtype="float64")
        return cls(mean=float(arr.mean()), std=float(arr.std() + 1e-9))

    def normalize(self, raw: float) -> float:
        z = (raw - self.mean) / self.std
        return _sigmoid(z)


# ---------------------------------------------------------------- Platt


@dataclass(slots=True, frozen=True)
class PlattParams:
    a: float
    b: float

    @classmethod
    def fit(cls, raw_scores: Iterable[float], labels: Iterable[int]) -> "PlattParams":
        """Fit `σ(a*raw + b)` with sklearn's LogisticRegression on (raw, label) pairs.

        `labels` are binary (0 = irrelevant, 1 = relevant).
        """
        from sklearn.linear_model import LogisticRegression  # local — heavy import

        X = np.asarray(list(raw_scores), dtype="float64").reshape(-1, 1)
        y = np.asarray(list(labels), dtype="int64")
        if len(np.unique(y)) < 2:
            log.warning("Platt fit needs both classes; falling back to identity")
            return cls(a=1.0, b=0.0)
        lr = LogisticRegression().fit(X, y)
        return cls(a=float(lr.coef_[0, 0]), b=float(lr.intercept_[0]))

    def normalize(self, raw: float) -> float:
        return _sigmoid(self.a * raw + self.b)


# --------------------------------------------------------------- registry


@dataclass(slots=True)
class CalibrationRegistry:
    """Holds per-retriever calibration params on disk: `cache_dir/calibration.json`."""

    cache_dir: Path
    _params: dict[str, dict] | None = None

    def _load(self) -> dict[str, dict]:
        if self._params is None:
            path = self.cache_dir / "calibration.json"
            if path.exists():
                try:
                    self._params = json.loads(path.read_text())
                except Exception:  # noqa: BLE001
                    self._params = {}
            else:
                self._params = {}
        return self._params

    def save_zscore(self, retriever: str, params: ZScoreParams) -> None:
        d = self._load()
        d[retriever] = {"mode": "zscore", "mean": params.mean, "std": params.std}
        (self.cache_dir / "calibration.json").write_text(json.dumps(d, indent=2))

    def save_platt(self, retriever: str, params: PlattParams) -> None:
        d = self._load()
        d[retriever] = {"mode": "platt", "a": params.a, "b": params.b}
        (self.cache_dir / "calibration.json").write_text(json.dumps(d, indent=2))

    def calibrator(self, retriever: str):
        d = self._load().get(retriever)
        if not d:
            return None
        if d["mode"] == "zscore":
            return ZScoreParams(mean=d["mean"], std=d["std"])
        if d["mode"] == "platt":
            return PlattParams(a=d["a"], b=d["b"])
        return None


# -------------------------------------------------- public normalization API


def normalize_batch(scores: list[float], retriever: str,
                    registry: CalibrationRegistry | None = None) -> list[float]:
    """Apply the configured normalization mode to a list of raw retriever scores.

    Picks the right calibrator based on `settings.normalization`. Falls back to
    min-max if the requested calibrator hasn't been trained yet for this
    retriever, so the system stays usable on a fresh install.
    """
    if not scores:
        return []
    mode = settings.normalization

    if mode == NormalizationMode.NONE:
        return list(scores)

    if mode in (NormalizationMode.ZSCORE, NormalizationMode.PLATT) and registry:
        cal = registry.calibrator(retriever)
        if cal is not None:
            return [cal.normalize(s) for s in scores]

    # Min-max fallback (or explicit MINMAX mode).
    arr = np.asarray(scores, dtype="float64")
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-9:
        return [0.5] * len(scores)
    return ((arr - lo) / (hi - lo)).tolist()
