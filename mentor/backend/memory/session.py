"""
Mentor — Ephemeral Encrypted Session State (Redis + in-memory TTL fallback).

Privacy-by-Design guarantees:
  1. Active conversation context is PII-scrubbed before buffering.
  2. Stored payload in Redis (or RAM fallback) is AES-256-GCM encrypted.
  3. Hard TTL (default 15 minutes) guarantees automatic wipe on inactivity.
  4. `clear_session` immediately deletes all keys on disconnect / session end.
"""
from __future__ import annotations
import json
import time
from typing import Any

from config import get_settings
from utils.crypto import decrypt_ephemeral, encrypt_ephemeral
from utils.logger import get_logger
from utils.pii import scrub_pii

log = get_logger(__name__)
settings = get_settings()

_redis_client: Any = None


class _EncryptedMemoryFallback:
    """In-memory TTL store holding only encrypted session blobs."""

    def __init__(self) -> None:
        self._store: dict[str, tuple[str, float | None]] = {}

    def _evict_if_expired(self, key: str) -> None:
        item = self._store.get(key)
        if item is not None:
            _, expires_at = item
            if expires_at is not None and time.monotonic() > expires_at:
                self._store.pop(key, None)

    async def get(self, key: str) -> str | None:
        self._evict_if_expired(key)
        item = self._store.get(key)
        return item[0] if item is not None else None

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        expires_at = (time.monotonic() + ex) if ex else None
        self._store[key] = (value, expires_at)

    async def delete(self, *keys: str) -> None:
        for k in keys:
            self._store.pop(k, None)

    async def ping(self) -> bool:
        return True


_memory_fallback = _EncryptedMemoryFallback()


async def _get_store() -> Any:
    """Return Redis async client if available and healthy, else encrypted RAM store."""
    global _redis_client
    if _redis_client is not None:
        return _redis_client

    try:
        import redis.asyncio as aioredis  # type: ignore

        client = aioredis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=1.5,
        )
        await client.ping()
        _redis_client = client
        log.info("Redis ephemeral store connected", extra={"url": settings.redis_url})
    except Exception:
        log.info("Redis unavailable — using encrypted in-memory TTL store")
        _redis_client = _memory_fallback
    return _redis_client


async def _read_encrypted_json(key: str, default: Any) -> Any:
    store = await _get_store()
    raw = await store.get(key)
    if not raw:
        return default
    try:
        decrypted = decrypt_ephemeral(raw)
        return json.loads(decrypted)
    except Exception:
        return default


async def _write_encrypted_json(key: str, value: Any) -> None:
    store = await _get_store()
    encrypted = encrypt_ephemeral(json.dumps(value, ensure_ascii=False))
    await store.set(key, encrypted, ex=settings.session_ttl_seconds)


async def get_history(session_id: str) -> list[dict[str, str]]:
    """Retrieve decrypted conversation history for the active session."""
    return await _read_encrypted_json(f"mentor:session:{session_id}:history", [])


async def append_history(session_id: str, role: str, content: str) -> None:
    """Scrub PII, append turn, encrypt, and refresh 15-minute TTL."""
    history = await get_history(session_id)
    sanitized = scrub_pii(content)
    history.append({"role": role, "content": sanitized})
    if len(history) > 20:
        history = history[-20:]
    await _write_encrypted_json(f"mentor:session:{session_id}:history", history)


async def record_turn_emotion(session_id: str, label: str, confidence: float) -> None:
    """Append an emotion observation (label + confidence only, no transcript)."""
    emotions = await _read_encrypted_json(f"mentor:session:{session_id}:emotions", [])
    emotions.append({"label": label, "confidence": round(confidence, 4)})
    await _write_encrypted_json(f"mentor:session:{session_id}:emotions", emotions)


async def get_session_emotions(session_id: str) -> list[dict[str, Any]]:
    return await _read_encrypted_json(f"mentor:session:{session_id}:emotions", [])


async def set_meta(session_id: str, **kwargs: Any) -> None:
    meta = await get_meta(session_id)
    meta.update(kwargs)
    await _write_encrypted_json(f"mentor:session:{session_id}:meta", meta)


async def get_meta(session_id: str) -> dict[str, Any]:
    return await _read_encrypted_json(f"mentor:session:{session_id}:meta", {})


async def get_raw_stored_blob(session_id: str) -> str | None:
    """Expose raw stored value for privacy tests (verifying ciphertext at rest)."""
    store = await _get_store()
    return await store.get(f"mentor:session:{session_id}:history")


async def clear_session(session_id: str) -> None:
    """Immediately wipe all ephemeral session state."""
    store = await _get_store()
    keys = [
        f"mentor:session:{session_id}:history",
        f"mentor:session:{session_id}:emotions",
        f"mentor:session:{session_id}:meta",
    ]
    await store.delete(*keys)
    log.info("Ephemeral session wiped", extra={"session_id_prefix": session_id[:8]})
