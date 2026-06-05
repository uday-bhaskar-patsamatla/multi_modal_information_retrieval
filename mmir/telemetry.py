"""Prometheus telemetry — metrics and timers reused across modules.

All metrics are no-ops when `settings.enable_metrics` is False, so the rest of
the codebase can call `metrics.search_latency.labels(...).observe(...)` without
guarding every call site.
"""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import Iterator

from prometheus_client import Counter, Gauge, Histogram

from .config import settings


class _NoopMetric:
    def labels(self, *args, **kwargs):  # noqa: D401 — match prometheus API
        return self

    def inc(self, *_a, **_k):  # noqa: D401
        return None

    def observe(self, *_a, **_k):  # noqa: D401
        return None

    def set(self, *_a, **_k):  # noqa: D401
        return None


# Track names we've already registered in this process so re-imports don't
# raise `ValueError: Duplicated timeseries in CollectorRegistry`.
_REGISTERED: set[str] = set()


def _full_name(name: str) -> str:
    return f"{settings.metrics_namespace}_{name}"


def _counter(name: str, doc: str, labels: tuple[str, ...]) -> Counter | _NoopMetric:
    if not settings.enable_metrics:
        return _NoopMetric()
    full = _full_name(name)
    if full in _REGISTERED:
        return _NoopMetric()
    try:
        c = Counter(full, doc, labels)
    except ValueError:
        return _NoopMetric()
    _REGISTERED.add(full)
    return c


def _histogram(name: str, doc: str, labels: tuple[str, ...]) -> Histogram | _NoopMetric:
    if not settings.enable_metrics:
        return _NoopMetric()
    full = _full_name(name)
    if full in _REGISTERED:
        return _NoopMetric()
    try:
        h = Histogram(full, doc, labels,
                      buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
    except ValueError:
        return _NoopMetric()
    _REGISTERED.add(full)
    return h


def _gauge(name: str, doc: str, labels: tuple[str, ...]) -> Gauge | _NoopMetric:
    if not settings.enable_metrics:
        return _NoopMetric()
    full = _full_name(name)
    if full in _REGISTERED:
        return _NoopMetric()
    try:
        g = Gauge(full, doc, labels)
    except ValueError:
        return _NoopMetric()
    _REGISTERED.add(full)
    return g


# ---------------------------------------------------------------- counters
search_requests   = _counter("search_requests_total", "Search requests processed", ("mode",))
cache_lookups     = _counter("cache_lookups_total", "Cache lookups", ("op", "hit"))
rag_requests      = _counter("rag_requests_total", "RAG synthesis requests", ("status",))
errors            = _counter("errors_total", "Internal errors", ("kind",))

# ---------------------------------------------------------------- histograms
search_latency    = _histogram("search_latency_seconds", "End-to-end search latency", ("mode",))
stage_latency     = _histogram("stage_latency_seconds", "Per-stage latency",
                               ("stage",))      # sparse / dense / rerank / image / fusion
rag_latency       = _histogram("rag_latency_seconds", "RAG synthesis latency", ("model",))

# ----------------------------------------------------------------- gauges
indexed_documents = _gauge("indexed_documents", "Document count per modality", ("modality",))


@contextmanager
def timer(metric, **labels) -> Iterator[None]:
    """Observe wall-clock time into a labeled Histogram."""
    t0 = perf_counter()
    try:
        yield
    finally:
        try:
            metric.labels(**labels).observe(perf_counter() - t0)
        except Exception:  # noqa: BLE001 — telemetry must never break business logic
            pass
