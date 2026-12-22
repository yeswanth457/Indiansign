"""
Redis High-Speed Cache, Temporal Landmark Buffer & Telemetry Store for RT-STAMP-SLR.
Uses Redis when available (127.0.0.1:6379) and degrades gracefully to an
in-memory store if the Redis service is not running.
"""

import json
import os
import time
from collections import deque
from typing import Any, Dict, Optional

try:
    import redis
    REDIS_PKG_AVAILABLE = True
except ImportError:
    REDIS_PKG_AVAILABLE = False


class RedisStateStore:
    """Thread-safe Redis wrapper with automatic in-memory fallback."""

    def __init__(self, redis_url: Optional[str] = None):
        self.redis_url = redis_url or os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")
        self.client = None
        self.connected = False

        # In-memory fallback structures
        self._mem_cache: Dict[str, tuple] = {}
        self._mem_buffers: Dict[str, deque] = {}
        self._mem_telemetry = {
            "frames_processed": 0,
            "cache_hits": 0,
            "last_inference_ms": 0.0,
        }

        self.connect()

    def connect(self) -> bool:
        if not REDIS_PKG_AVAILABLE:
            self.connected = False
            return False
        try:
            client = redis.Redis.from_url(
                self.redis_url,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
                decode_responses=True,
            )
            if client.ping():
                self.client = client
                self.connected = True
                return True
        except Exception:
            self.client = None
            self.connected = False
        return False

    @property
    def backend_name(self) -> str:
        return "Redis" if self.connected else "In-Memory Fallback"

    def get_json(self, key: str) -> Optional[Any]:
        if self.connected and self.client is not None:
            try:
                raw = self.client.get(key)
                if raw is not None:
                    self.client.hincrby("isl:telemetry", "cache_hits", 1)
                    return json.loads(raw)
                return None
            except Exception:
                self.connected = False

        entry = self._mem_cache.get(key)
        if entry is not None:
            val, exp = entry
            if exp is None or time.monotonic() < exp:
                self._mem_telemetry["cache_hits"] += 1
                return val
            del self._mem_cache[key]
        return None

    def set_json(self, key: str, value: Any, ttl_seconds: int = 300):
        if self.connected and self.client is not None:
            try:
                self.client.setex(key, ttl_seconds, json.dumps(value))
                return
            except Exception:
                self.connected = False

        exp = time.monotonic() + ttl_seconds if ttl_seconds else None
        self._mem_cache[key] = (value, exp)

    def push_landmark_frame(self, session_id: str, summary: Dict, max_len: int = 30):
        key = f"isl:landmarks:{session_id}"
        if self.connected and self.client is not None:
            try:
                pipe = self.client.pipeline()
                pipe.lpush(key, json.dumps(summary))
                pipe.ltrim(key, 0, max_len - 1)
                pipe.expire(key, 120)
                pipe.execute()
                return
            except Exception:
                self.connected = False

        buf = self._mem_buffers.setdefault(key, deque(maxlen=max_len))
        buf.appendleft(summary)

    def record_telemetry(self, inference_ms: float):
        if self.connected and self.client is not None:
            try:
                pipe = self.client.pipeline()
                pipe.hincrby("isl:telemetry", "frames_processed", 1)
                pipe.hset("isl:telemetry", "last_inference_ms", round(float(inference_ms), 2))
                pipe.execute()
                return
            except Exception:
                self.connected = False

        self._mem_telemetry["frames_processed"] += 1
        self._mem_telemetry["last_inference_ms"] = round(float(inference_ms), 2)

    def get_telemetry(self) -> Dict[str, Any]:
        if self.connected and self.client is not None:
            try:
                raw = self.client.hgetall("isl:telemetry")
                return {
                    "backend": "Redis",
                    "connected": True,
                    "frames_processed": int(raw.get("frames_processed", 0)),
                    "cache_hits": int(raw.get("cache_hits", 0)),
                    "last_inference_ms": float(raw.get("last_inference_ms", 0.0)),
                }
            except Exception:
                self.connected = False

        return {
            "backend": "In-Memory Fallback",
            "connected": False,
            "frames_processed": self._mem_telemetry["frames_processed"],
            "cache_hits": self._mem_telemetry["cache_hits"],
            "last_inference_ms": self._mem_telemetry["last_inference_ms"],
        }
