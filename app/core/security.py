import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache

import numpy as np
from fastapi import Depends, HTTPException, Request

from app.core.config import Settings, get_settings

EVENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_event_id(event_id: str) -> str:
    """Validate event_id to prevent path traversal and unbounded keys."""
    if not EVENT_ID_RE.match(event_id):
        raise HTTPException(422, "Invalid event_id: use 1-64 characters from [A-Za-z0-9_-]")
    return event_id


def _extract_api_key(request: Request) -> str | None:
    key = request.headers.get("X-API-Key")
    if key:
        return key.strip()
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def require_admin(request: Request, settings: Settings = Depends(get_settings)) -> None:
    """Enforce ADMIN_API_KEY on administrative endpoints when configured."""
    if not settings.admin_api_key:
        return
    provided = _extract_api_key(request)
    if not provided:
        raise HTTPException(401, "Missing admin API key")
    if not hmac.compare_digest(provided, settings.admin_api_key):
        raise HTTPException(403, "Invalid admin API key")


def sign_image_token(image_id: str, event_id: str, secret: str, ttl_sec: int = 3600) -> str:
    exp = int(time.time()) + max(1, ttl_sec)
    payload = f"{image_id}:{event_id}:{exp}".encode()
    sig = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    return f"{exp}.{sig}"


def verify_image_token(token: str, image_id: str, event_id: str, secret: str) -> bool:
    try:
        exp_str, sig = token.split(".", 1)
        exp = int(exp_str)
    except ValueError:
        return False
    if exp < int(time.time()):
        return False
    payload = f"{image_id}:{event_id}:{exp}".encode()
    expected = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


def build_image_url(image_id: str, event_id: str, settings: Settings) -> str:
    base = f"/images/{image_id}/file"
    if not settings.signing_secret:
        return base
    tok = sign_image_token(image_id, event_id, settings.signing_secret, settings.url_ttl_sec)
    return f"{base}?token={tok}"


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-key sliding-window rate limiter (60s window)."""

    def __init__(self, window_sec: float = 60.0) -> None:
        self.window_sec = window_sec
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window_sec
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(self.window_sec - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            if len(self._hits) > 10000:
                stale = [k for k, dq in self._hits.items() if not dq or dq[-1] <= cutoff]
                for k in stale:
                    del self._hits[k]
        return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter()


def _client_ip(request: Request) -> str:
    xff = request.headers.get("X-Forwarded-For", "")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(bucket: str, limit_attr: str = "rate_limit_per_min"):
    """FastAPI dependency enforcing per-IP sliding-window rate limits."""
    def _dep(request: Request, settings: Settings = Depends(get_settings)) -> None:
        limit = int(getattr(settings, limit_attr, 0))
        if limit <= 0:
            return
        client_ip = _client_ip(request)
        ok, retry_after = rate_limiter.check(f"{bucket}:{client_ip}", limit)
        if not ok:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Try again shortly.",
                headers={"Retry-After": str(retry_after)},
            )
    return _dep


# --- Biometric embedding protection ---

@lru_cache(maxsize=4)
def _orthogonal_matrix(key: str, dim: int = 512) -> np.ndarray:
    """Deterministic key-derived orthogonal matrix Q (Q^T Q = I) for cancelable embeddings."""
    seed_bytes = hashlib.sha256(b"grabpic-ortho-v1:" + key.encode()).digest()
    seed = int.from_bytes(seed_bytes[:8], "big")
    mat = np.random.default_rng(seed).standard_normal((dim, dim))
    q, r = np.linalg.qr(mat)
    # Fix sign ambiguity of QR decomposition so Q is canonical across platforms
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return (q * signs).astype(np.float32)


def protect_embedding(vec: np.ndarray, key: str) -> np.ndarray:
    """Project an L2-normalized embedding via a keyed orthogonal transform (preserves cosine similarity)."""
    arr = np.asarray(vec, dtype=np.float32)
    if not key:
        return arr
    q = _orthogonal_matrix(key, arr.shape[0])
    out = q @ arr
    norm = float(np.linalg.norm(out))
    return (out / norm).astype(np.float32) if norm > 0 else out.astype(np.float32)


def _derive_enc_mac_keys(key: str) -> tuple[bytes, bytes]:
    master = hashlib.sha256(b"grabpic-enc-v1:" + key.encode()).digest()
    enc_k = hmac.new(master, b"enc", hashlib.sha256).digest()
    mac_k = hmac.new(master, b"mac", hashlib.sha256).digest()
    return enc_k, mac_k


def _keystream(enc_k: bytes, nonce: bytes, length: int) -> bytes:
    blocks = []
    counter = 0
    while sum(len(b) for b in blocks) < length:
        blocks.append(hmac.new(enc_k, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest())
        counter += 1
    return b"".join(blocks)[:length]


def encrypt_embedding_bytes(vec: np.ndarray, key: str, aad: bytes = b"") -> bytes | None:
    """Encrypt raw float32 embedding bytes with nonce + HMAC-SHA256-CTR + Encrypt-then-MAC."""
    if not key:
        return None
    raw = np.asarray(vec, dtype=np.float32).tobytes()
    enc_k, mac_k = _derive_enc_mac_keys(key)
    nonce = secrets.token_bytes(16)
    stream = _keystream(enc_k, nonce, len(raw))
    ct = bytes(a ^ b for a, b in zip(raw, stream))
    tag = hmac.new(mac_k, b"v1" + nonce + aad + ct, hashlib.sha256).digest()
    return b"GP1" + nonce + tag + ct


def decrypt_embedding_bytes(blob: bytes, key: str, aad: bytes = b"") -> np.ndarray:
    """Verify MAC and decrypt raw float32 embedding bytes."""
    if not blob.startswith(b"GP1") or len(blob) < 3 + 16 + 32:
        raise ValueError("Malformed encrypted embedding")
    nonce = blob[3:19]
    tag = blob[19:51]
    ct = blob[51:]
    enc_k, mac_k = _derive_enc_mac_keys(key)
    expected = hmac.new(mac_k, b"v1" + nonce + aad + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("Embedding MAC verification failed")
    stream = _keystream(enc_k, nonce, len(ct))
    raw = bytes(a ^ b for a, b in zip(ct, stream))
    return np.frombuffer(raw, dtype=np.float32).copy()
