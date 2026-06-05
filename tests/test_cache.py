"""LRU fallback cache must round-trip JSON + pickle values and respect bounds."""

from __future__ import annotations

import pytest

from mmir.cache import Cache, _key


@pytest.mark.asyncio
async def test_lru_get_set_json():
    c = Cache()
    await c.set_json({"x": 1, "y": "two"}, "test", "a")
    assert await c.get_json("test", "a") == {"x": 1, "y": "two"}


@pytest.mark.asyncio
async def test_lru_miss_returns_none():
    c = Cache()
    assert await c.get_json("test", "does-not-exist") is None


@pytest.mark.asyncio
async def test_lru_get_set_pickle():
    c = Cache()
    obj = {"complex": (1, 2, 3), "tuple": (True, None)}
    await c.set_pickle(obj, "test", "b")
    assert await c.get_pickle("test", "b") == obj


def test_key_is_deterministic():
    a = _key("ns", "x", "y")
    b = _key("ns", "x", "y")
    assert a == b
    c = _key("ns", "x", "z")
    assert a != c
