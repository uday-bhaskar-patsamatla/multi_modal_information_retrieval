"""Score calibration must be stable and bounded."""

from __future__ import annotations

from mmir.retrieval.normalization import PlattParams, ZScoreParams, normalize_batch
from mmir.config import NormalizationMode, settings


def test_zscore_maps_to_unit_interval():
    p = ZScoreParams.from_scores([0.1, 0.2, 0.3, 0.4, 0.5])
    for raw in [-1.0, 0.0, 0.3, 1.0]:
        out = p.normalize(raw)
        assert 0.0 <= out <= 1.0


def test_zscore_preserves_order():
    p = ZScoreParams.from_scores([0.1, 0.2, 0.3, 0.4, 0.5])
    vals = [p.normalize(x) for x in [0.05, 0.25, 0.45, 0.65]]
    assert vals == sorted(vals)


def test_platt_identity_when_constant_labels():
    # Both classes missing — should fall back without raising.
    p = PlattParams.fit([0.1, 0.2, 0.3], [1, 1, 1])
    out = p.normalize(0.2)
    assert 0.0 <= out <= 1.0


def test_normalize_batch_falls_back_to_minmax_without_registry():
    out = normalize_batch([0.1, 0.2, 0.3], retriever="BM25", registry=None)
    assert out[0] == 0.0
    assert out[-1] == 1.0
    assert abs(out[1] - 0.5) < 1e-9


def test_normalize_batch_constant_scores():
    out = normalize_batch([0.5, 0.5, 0.5], retriever="BM25", registry=None)
    assert out == [0.5, 0.5, 0.5]


def test_normalize_mode_none_returns_raw():
    original = settings.normalization
    try:
        settings.normalization = NormalizationMode.NONE
        out = normalize_batch([0.1, 0.9], retriever="BM25", registry=None)
        assert out == [0.1, 0.9]
    finally:
        settings.normalization = original
