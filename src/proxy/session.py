"""
Session cache for masking registries.

Stores MaskingResult.registry per session_id so de-masking can happen
after the LLM response arrives (including streaming).

Backends:
    memory — in-process dict (dev / single-worker use only)
    redis  — production-grade, works across multiple workers
"""

from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from typing import Any

from src.schema.entities import MaskingResult, PlaceholderEntry
from src.schema.categories import PiiCategory


class BaseSessionCache(ABC):
    @abstractmethod
    def save(self, session_id: str, result: MaskingResult, ttl: int = 3600) -> None: ...

    @abstractmethod
    def load(self, session_id: str) -> MaskingResult | None: ...

    @abstractmethod
    def delete(self, session_id: str) -> None: ...

    @staticmethod
    def new_id() -> str:
        return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# In-memory backend
# ---------------------------------------------------------------------------


class MemorySessionCache(BaseSessionCache):
    def __init__(self) -> None:
        self._store: dict[str, MaskingResult] = {}

    def save(self, session_id: str, result: MaskingResult, ttl: int = 3600) -> None:
        # TTL is intentionally ignored in the memory backend (dev only)
        self._store[session_id] = result

    def load(self, session_id: str) -> MaskingResult | None:
        return self._store.get(session_id)

    def delete(self, session_id: str) -> None:
        self._store.pop(session_id, None)


# ---------------------------------------------------------------------------
# Redis backend
# ---------------------------------------------------------------------------


class RedisSessionCache(BaseSessionCache):
    """Redis-backed session store. Requires `redis` package."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0") -> None:
        try:
            import redis as redis_lib  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError("Install 'redis' to use RedisSessionCache.") from exc

        self._client = redis_lib.from_url(redis_url, decode_responses=True)

    @staticmethod
    def _serialise(result: MaskingResult) -> str:
        return result.model_dump_json()

    @staticmethod
    def _deserialise(raw: str) -> MaskingResult:
        data: dict[str, Any] = json.loads(raw)
        return MaskingResult.model_validate(data)

    def save(self, session_id: str, result: MaskingResult, ttl: int = 3600) -> None:
        self._client.setex(session_id, ttl, self._serialise(result))

    def load(self, session_id: str) -> MaskingResult | None:
        raw = self._client.get(session_id)
        return self._deserialise(raw) if raw else None

    def delete(self, session_id: str) -> None:
        self._client.delete(session_id)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_session_cache(backend: str = "memory", **kwargs: Any) -> BaseSessionCache:
    match backend:
        case "memory":
            return MemorySessionCache()
        case "redis":
            return RedisSessionCache(**kwargs)
        case _:
            raise ValueError(f"Unknown session cache backend: {backend!r}")
