from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional

try:
    import orjson as jsonlib

    def _dumps(o: Any) -> bytes:
        return jsonlib.dumps(o)

    def _loads(b: bytes) -> Any:
        return jsonlib.loads(b)

except Exception:
    import json as jsonlib

    def _dumps(o: Any) -> bytes:
        return json.dumps(o).encode("utf-8")

    def _loads(b: bytes) -> Any:
        return json.loads(b)


class SessionStore:
    def get(self, session_id: str) -> Dict[str, Any]:
        raise NotImplementedError

    def set(self, session_id: str, data: Dict[str, Any], ttl_seconds: int) -> None:
        raise NotImplementedError


class InMemoryStore(SessionStore):
    def __init__(self) -> None:
        self._mem: Dict[str, Dict[str, Any]] = {}
        self._exp: Dict[str, float] = {}

    def get(self, session_id: str) -> Dict[str, Any]:
        now = time.time()
        exp = self._exp.get(session_id, 0)
        if exp and exp < now:
            self._mem.pop(session_id, None)
            self._exp.pop(session_id, None)
            return {}
        return dict(self._mem.get(session_id, {}))

    def set(self, session_id: str, data: Dict[str, Any], ttl_seconds: int) -> None:
        self._mem[session_id] = dict(data or {})
        self._exp[session_id] = time.time() + max(1, int(ttl_seconds))


# TODO: make sure this implementation works for redis
class RedisStore(SessionStore):
    def __init__(self, url: Optional[str] = None) -> None:
        import redis  # type: ignore

        resolved_url: str = url or os.getenv("REDIS_URL") or "redis://localhost:6379/0"
        self.r = redis.from_url(resolved_url)

    def _key(self, session_id: str) -> str:
        return f"juskiwi:sess:{session_id}"

    def get(self, session_id: str) -> Dict[str, Any]:
        v = self.r.get(self._key(session_id))
        if not v:
            return {}
        try:
            return _loads(v)
        except Exception:
            return {}

    def set(self, session_id: str, data: Dict[str, Any], ttl_seconds: int) -> None:
        self.r.set(
            self._key(session_id), _dumps(data or {}), ex=max(1, int(ttl_seconds))
        )


def build_store(kind: str, **kwargs) -> SessionStore:
    kind = (kind or "memory").lower()
    if kind == "memory":
        return InMemoryStore()
    if kind == "redis":
        return RedisStore(kwargs.get("url"))
    raise ValueError(f"Unknown session store kind: {kind}")
