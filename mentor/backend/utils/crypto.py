"""
Mentor — Privacy-by-Design cryptographic helpers.

1. Salted HMAC-SHA256 for irreversible anonymization (user identities & session hashes).
2. Ephemeral authenticated symmetric encryption (AES-256-GCM when `cryptography`
   is installed, or HMAC-SHA256 authenticated CTR stream cipher fallback in stdlib)
   for encrypting active session state in RAM / Redis.
"""
from __future__ import annotations
import base64
import hashlib
import hmac
import os
import secrets

from config import get_settings

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # type: ignore

    _HAS_AESGCM = True
except ImportError:
    _HAS_AESGCM = False


# Ephemeral in-process key generated on startup if EPHEMERAL_ENCRYPTION_KEY is unset.
# Because this lives solely in process RAM, restarting the server makes old
# Redis blobs permanently undecryptable — strengthening forward privacy.
_RUNTIME_EPHEMERAL_KEY: bytes = os.urandom(32)


def _get_salt() -> bytes:
    """Return the configured salt as bytes."""
    return get_settings().anon_hash_salt.encode("utf-8")


def _get_aes_key() -> bytes:
    """Return a 32-byte key for ephemeral session encryption."""
    configured = get_settings().ephemeral_encryption_key
    if configured:
        return hashlib.sha256(configured.encode("utf-8")).digest()
    return _RUNTIME_EPHEMERAL_KEY


def hash_identity(raw_identity: str) -> str:
    """
    Produce a salted HMAC-SHA256 hex digest for a PII identifier
    (phone number, email) or session ID. Irreversible without salt,
    and disconnected from sessions.
    """
    salt = _get_salt()
    return hmac.new(salt, raw_identity.encode("utf-8"), hashlib.sha256).hexdigest()


def hash_session_id(session_id: str) -> str:
    """Derive the anonymous session hash stored in the sessions table."""
    salt = _get_salt()
    return hmac.new(salt, f"session:{session_id}".encode("utf-8"), hashlib.sha256).hexdigest()


def generate_session_hash() -> str:
    """Generate a cryptographically random 32-byte hex string."""
    return secrets.token_hex(32)


def constant_time_compare(a: str, b: str) -> bool:
    """Timing-safe string comparison."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def encrypt_ephemeral(plaintext: str) -> str:
    """
    Encrypt an ephemeral session state payload before storing in Redis.
    Uses AES-256-GCM when `cryptography` is installed; otherwise uses an
    HMAC-SHA256 authenticated SHA256-CTR stream cipher in Python stdlib.
    """
    key = _get_aes_key()
    data = plaintext.encode("utf-8")
    nonce = os.urandom(12)

    if _HAS_AESGCM:
        ct = AESGCM(key).encrypt(nonce, data, None)
        return "gcm:" + base64.b64encode(nonce + ct).decode("ascii")

    # Authenticated stream cipher fallback (stdlib only)
    keystream = bytearray()
    counter = 0
    while len(keystream) < len(data):
        block = hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest()
        keystream.extend(block)
        counter += 1
    ct_bytes = bytes(a ^ b for a, b in zip(data, keystream))
    tag = hmac.new(key, nonce + ct_bytes, hashlib.sha256).digest()
    return "ctr:" + base64.b64encode(nonce + tag + ct_bytes).decode("ascii")


def decrypt_ephemeral(token: str) -> str:
    """Decrypt an ephemeral session token produced by `encrypt_ephemeral`."""
    key = _get_aes_key()
    if token.startswith("gcm:") and _HAS_AESGCM:
        raw = base64.b64decode(token[4:])
        nonce, ct = raw[:12], raw[12:]
        return AESGCM(key).decrypt(nonce, ct, None).decode("utf-8")

    if token.startswith("ctr:"):
        raw = base64.b64decode(token[4:])
        nonce, tag, ct_bytes = raw[:12], raw[12:44], raw[44:]
        expected = hmac.new(key, nonce + ct_bytes, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected):
            raise ValueError("Ephemeral session payload failed integrity check")
        keystream = bytearray()
        counter = 0
        while len(keystream) < len(ct_bytes):
            block = hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest()
            keystream.extend(block)
            counter += 1
        pt = bytes(a ^ b for a, b in zip(ct_bytes, keystream))
        return pt.decode("utf-8")

    raise ValueError("Unsupported ephemeral token format")
