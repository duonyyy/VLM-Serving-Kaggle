"""Bounded, thread-safe response LRU with monotonic expiry and owned JSON values."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import threading
import time
from typing import Any
from pydantic import BaseModel


def _observed_latency(value: Any) -> float:
    if not isinstance(value, (int, float)):
        return 0.0
    try:
        latency = float(value)
        return latency if math.isfinite(latency) and latency >= 0 else 0.0
    except OverflowError:
        return 0.0


class CacheStats(BaseModel):
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    rejections: int = 0
    total_entries: int = 0
    max_entries: int = 1000
    total_bytes: int = 0
    max_bytes: int = 64 * 1024 * 1024
    max_entry_bytes: int = 1024 * 1024
    saved_latency_ms: float = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class CacheEntry:
    def __init__(self, key: str, value: dict[str, Any], ttl_seconds: float | None = None) -> None:
        self.key = key
        self.serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.size_bytes = len(key.encode("utf-8")) + len(self.serialized)
        self.created_at = time.monotonic()
        self.expires_at = self.created_at + ttl_seconds if ttl_seconds is not None else None
        timing = value.get("timing")
        self.source_latency_ms = _observed_latency(timing.get("total_ms") if isinstance(timing, dict) else None)

    @property
    def value(self) -> dict[str, Any]:
        return json.loads(self.serialized)

    def is_expired(self, now: float | None = None) -> bool:
        return self.expires_at is not None and (time.monotonic() if now is None else now) >= self.expires_at


class InferenceCache:
    """Bytes count UTF-8 keys + stored JSON, not Python process RSS.

    All state mutations and snapshots are protected by one RLock.
    """
    def __init__(self, max_entries: int = 1000, default_ttl_sec: float | None = 3600.0,
                 max_bytes: int = 64 * 1024 * 1024, max_entry_bytes: int = 1024 * 1024) -> None:
        if min(max_entries, max_bytes, max_entry_bytes) < 0:
            raise ValueError("Cache capacities must be non-negative")
        self._validate_ttl(default_ttl_sec)
        self.max_entries = max_entries
        self.default_ttl_sec = default_ttl_sec
        self.max_bytes = max_bytes
        self.max_entry_bytes = max_entry_bytes
        self._cache: collections.OrderedDict[str, CacheEntry] = collections.OrderedDict()
        self._lock = threading.RLock()
        self._stats = self._new_stats()
        self._generation = 0

    def _new_stats(self) -> CacheStats:
        return CacheStats(max_entries=self.max_entries, max_bytes=self.max_bytes, max_entry_bytes=self.max_entry_bytes)

    @staticmethod
    def _validate_ttl(ttl: float | None) -> None:
        if ttl is not None and (not math.isfinite(ttl) or ttl < 0):
            raise ValueError("Cache TTL must be finite and non-negative, or None")

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def stats(self) -> CacheStats:
        with self._lock:
            self._expire(time.monotonic())
            return self._stats.model_copy()

    @staticmethod
    def generate_key(endpoint: str, model: str, prompt: str, image_bytes_or_url: str | bytes,
                     extra_params: dict[str, Any] | None = None) -> str:
        """Legacy call signature retained; structured fields avoid concatenation collisions."""
        image = {"sha256": hashlib.sha256(image_bytes_or_url).hexdigest()} if isinstance(image_bytes_or_url, bytes) else {"text": image_bytes_or_url}
        value = {"endpoint": endpoint, "model": model, "prompt": prompt, "image": image, "params": extra_params or {}}
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()

    def _remove(self, key: str, *, expired: bool = False) -> None:
        entry = self._cache.pop(key)
        self._stats.total_bytes -= entry.size_bytes
        self._stats.total_entries = len(self._cache)
        self._stats.evictions += 1
        self._stats.expirations += int(expired)

    def _expire(self, now: float) -> None:
        for key in [key for key, entry in self._cache.items() if entry.is_expired(now)]:
            self._remove(key, expired=True)

    def expire(self) -> None:
        with self._lock:
            self._expire(time.monotonic())

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            self._expire(time.monotonic())
            entry = self._cache.get(key)
            if entry is None:
                self._stats.misses += 1
                return None
            self._cache.move_to_end(key)
            self._stats.hits += 1
            self._stats.saved_latency_ms += entry.source_latency_ms
            return entry.value

    def set(self, key: str, value: dict[str, Any], ttl_seconds: float | None = None,
            *, generation: int | None = None, source_latency_ms: float | None = None) -> bool:
        ttl = self.default_ttl_sec if ttl_seconds is None else ttl_seconds
        self._validate_ttl(ttl)
        entry = CacheEntry(key, value, ttl)
        if source_latency_ms is not None:
            entry.source_latency_ms = _observed_latency(source_latency_ms)
        with self._lock:
            self._expire(time.monotonic())
            if generation is not None and generation != self._generation:
                return False
            if key in self._cache:
                old = self._cache.pop(key)
                self._stats.total_bytes -= old.size_bytes
                self._stats.total_entries = len(self._cache)
            if not self.max_entries or not self.max_bytes or not self.max_entry_bytes or ttl == 0 or entry.size_bytes > min(self.max_bytes, self.max_entry_bytes):
                self._stats.rejections += 1
                return False
            while len(self._cache) >= self.max_entries or self._stats.total_bytes + entry.size_bytes > self.max_bytes:
                self._remove(next(iter(self._cache)))
            self._cache[key] = entry
            self._stats.total_entries = len(self._cache)
            self._stats.total_bytes += entry.size_bytes
            return True

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._generation += 1
            self._stats = self._new_stats()

    def __len__(self) -> int:
        return self.stats.total_entries
