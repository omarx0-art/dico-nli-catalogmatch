"""Small thread-safe-free (event-loop-owned) LRU cache with TTL."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class CacheEntry:
    value: dict
    source: str
    expires_at: float


class TTLCache:
    def __init__(self, max_size: int, ttl_s: int) -> None:
        self.max_size = max_size
        self.ttl_s = ttl_s
        self._data: OrderedDict[str, CacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(text1: str, text2: str) -> str:
        payload = f"{text1.strip().lower()}\x1f{text2.strip().lower()}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def get(self, key: str) -> CacheEntry | None:
        entry = self._data.get(key)
        if entry is None:
            self.misses += 1
            return None
        if entry.expires_at < time.time():
            self._data.pop(key, None)
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return entry

    def set(self, key: str, value: dict, source: str) -> None:
        self._data[key] = CacheEntry(
            value=value, source=source, expires_at=time.time() + self.ttl_s
        )
        self._data.move_to_end(key)
        while len(self._data) > self.max_size:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()

    def __len__(self) -> int:
        return len(self._data)
