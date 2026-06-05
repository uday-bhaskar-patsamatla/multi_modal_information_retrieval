"""Async cache abstraction with Redis backend + in-process fallback.

The cache sits in front of two hot paths:
1. Query embeddings — encoding a query with SBERT/CLIP is ~50ms; for repeat
   queries we'd rather hit Redis (sub-ms).
2. Whole `SearchResult` payloads — for power-law healthcare queries this can
   bypass the neural net entirely.

When `settings.redis_url` is None or Redis is unreachable, falls back to an
in-process LRU cache so dev / single-replica deployments still benefit. Never
raises — caching must not break business logic.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import pickle
from collections import OrderedDict
from typing import Any

from .config import settings
from .logging_config import get_logger
from .telemetry import cache_lookups

log = get_logger(__name__)


def _key(namespace: str, *parts: str) -> str:
    """Stable key built from a SHA1 of the concatenated parts (cheap, collision-safe enough)."""
    h = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()
    return f"{settings.cache_namespace}:{namespace}:{h}"


# ---------------------------------------------------------------- backends


class _LRUBackend:
    """Bounded in-process LRU cache. Thread-safe via the GIL."""

    def __init__(self, max_items: int = 4096) -> None:
        self._max = max_items
        self._d: OrderedDict[str, bytes] = OrderedDict()

    async def get(self, key: str) -> bytes | None:
        if key not in self._d:
            return None
        self._d.move_to_end(key)
        return self._d[key]

    async def set(self, key: str, value: bytes, ttl: int) -> None:
        self._d[key] = value
        self._d.move_to_end(key)
        while len(self._d) > self._max:
            self._d.popitem(last=False)

    async def close(self) -> None:
        self._d.clear()


class _RedisBackend:
    """Async Redis backend. Lazy-imported so the package works without redis-py."""

    def __init__(self, url: str) -> None:
        import redis.asyncio as redis  # local import — optional dep
        self._client = redis.from_url(url)

    async def get(self, key: str) -> bytes | None:
        try:
            return await self._client.get(key)
        except Exception as e:  # noqa: BLE001
            log.warning("Redis GET failed (%s) — degrading to no-cache", e)
            return None

    async def set(self, key: str, value: bytes, ttl: int) -> None:
        try:
            await self._client.set(key, value, ex=ttl)
        except Exception as e:  # noqa: BLE001
            log.warning("Redis SET failed (%s) — degrading to no-cache", e)

    async def close(self) -> None:
        await self._client.aclose()


# -------------------------------------------------------------- public facade


class Cache:
    """Front-door cache. Pick the backend once at startup."""

    def __init__(self) -> None:
        if settings.redis_url:
            try:
                self.backend: _RedisBackend | _LRUBackend = _RedisBackend(settings.redis_url)
                log.info("Cache backend: Redis @ %s", settings.redis_url)
            except Exception as e:  # noqa: BLE001
                log.warning("Redis init failed (%s) — falling back to in-process LRU", e)
                self.backend = _LRUBackend()
        else:
            self.backend = _LRUBackend()
            log.info("Cache backend: in-process LRU (set MMIR_REDIS_URL to enable Redis)")

    # ---- typed wrappers --------------------------------------------------

    async def get_json(self, namespace: str, *parts: str) -> Any | None:
        raw = await self.backend.get(_key(namespace, *parts))
        if raw is None:
            cache_lookups.labels(op=namespace, hit="miss").inc()
            return None
        cache_lookups.labels(op=namespace, hit="hit").inc()
        try:
            return json.loads(raw)
        except Exception:  # noqa: BLE001 — never crash on cache corruption
            return None

    async def set_json(self, value: Any, namespace: str, *parts: str,
                       ttl: int | None = None) -> None:
        await self.backend.set(
            _key(namespace, *parts),
            json.dumps(value, default=str).encode("utf-8"),
            ttl or settings.cache_ttl_seconds,
        )

    async def get_pickle(self, namespace: str, *parts: str) -> Any | None:
        raw = await self.backend.get(_key(namespace, *parts))
        if raw is None:
            cache_lookups.labels(op=namespace, hit="miss").inc()
            return None
        cache_lookups.labels(op=namespace, hit="hit").inc()
        try:
            return pickle.loads(raw)
        except Exception:  # noqa: BLE001
            return None

    async def set_pickle(self, value: Any, namespace: str, *parts: str,
                         ttl: int | None = None) -> None:
        try:
            await self.backend.set(
                _key(namespace, *parts), pickle.dumps(value),
                ttl or settings.cache_ttl_seconds,
            )
        except Exception as e:  # noqa: BLE001
            log.debug("Cache set failed (%s)", e)

    # ---- sync helpers — for use in non-async code paths -----------------

    def get_sync(self, namespace: str, *parts: str, mode: str = "json") -> Any | None:
        coro = self.get_pickle if mode == "pickle" else self.get_json
        return asyncio.run(coro(namespace, *parts))

    def set_sync(self, value: Any, namespace: str, *parts: str, mode: str = "json",
                 ttl: int | None = None) -> None:
        coro = self.set_pickle if mode == "pickle" else self.set_json
        asyncio.run(coro(value, namespace, *parts, ttl=ttl))

    async def close(self) -> None:
        await self.backend.close()


# Single process-wide cache.
cache = Cache()
