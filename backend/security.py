from __future__ import annotations
import base64
from collections import deque
import hashlib
import hmac
import json
import os
import pathlib
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple
import cv2
from fastapi import HTTPException, Request
from ai_core.video_norm import probe_video_stream


def _parse_bool_env(val: Optional[str], default: bool = False) -> bool:
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode(data + pad)


def verify_hs256_jwt(token: str, secret: str) -> bool:
    """Verify an HS256 JWT token using Python stdlib only."""
    parts = token.split(".")
    if len(parts) != 3:
        return False
    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64))
        if header.get("alg") != "HS256":
            return False
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            return False
        payload = json.loads(_b64url_decode(payload_b64))
        exp = payload.get("exp")
        if exp is not None and float(exp) < time.time():
            return False
        return True
    except Exception:
        return False


class SlidingWindowRateLimiter:
    """Redis-backed sliding window rate limiter with thread-safe in-memory fallback."""

    def __init__(
        self,
        redis_client: Any = None,
        limits: Optional[Dict[str, Tuple[int, int]]] = None,
        enabled: Optional[bool] = None,
    ) -> None:
        self._redis = redis_client
        self.enabled = (
            enabled
            if enabled is not None
            else _parse_bool_env(os.environ.get("RATE_LIMIT_ENABLED"), default=True)
        )
        self.limits: Dict[str, Tuple[int, int]] = limits or {
            "upload": (int(os.environ.get("RATE_LIMIT_UPLOAD_PER_HOUR", "20")), 3600),
            "process": (int(os.environ.get("RATE_LIMIT_PROCESS_PER_HOUR", "20")), 3600),
            "export": (int(os.environ.get("RATE_LIMIT_EXPORT_PER_HOUR", "30")), 3600),
            "default": (int(os.environ.get("RATE_LIMIT_DEFAULT_PER_MIN", "120")), 60),
        }
        self._lock = threading.Lock()
        self._windows: Dict[str, Deque[float]] = {}

    def check(self, client_key: str, bucket: str = "default") -> Tuple[bool, int]:
        if not self.enabled:
            return True, 0
        limit, window_sec = self.limits.get(bucket, self.limits["default"])
        if limit <= 0:
            return True, 0
        now = time.time()
        cutoff = now - window_sec
        rkey = f"smashlog:rl:{bucket}:{client_key}"

        if self._redis is not None:
            try:
                pipe = self._redis.pipeline()
                pipe.zremrangebyscore(rkey, "-inf", cutoff)
                pipe.zcard(rkey)
                pipe.zadd(rkey, {f"{now:.6f}": now})
                pipe.expire(rkey, window_sec + 1)
                results = pipe.execute()
                count = int(results[1])
                if count >= limit:
                    self._redis.zrem(rkey, f"{now:.6f}")
                    oldest = self._redis.zrange(rkey, 0, 0, withscores=True)
                    retry = int(max(1, window_sec - (now - float(oldest[0][1])))) if oldest else window_sec
                    return False, retry
                return True, 0
            except Exception:
                pass

        with self._lock:
            dq = self._windows.setdefault(rkey, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry = int(max(1, window_sec - (now - dq[0])))
                return False, retry
            dq.append(now)
            return True, 0

    def enforce(self, request: Request, bucket: str = "default") -> None:
        if not self.enabled:
            return
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            client_ip = forwarded.split(",")[0].strip()
        else:
            client_ip = request.client.host if request.client else "unknown"
        allowed, retry_after = self.check(client_ip, bucket)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Quá giới hạn yêu cầu. Vui lòng thử lại sau.",
                headers={"Retry-After": str(retry_after)},
            )


class AuthGuard:
    """Optional Bearer token / X-API-Key / HS256 JWT guard for mutating API routes."""

    def __init__(
        self,
        auth_required: Optional[bool] = None,
        api_token: Optional[str] = None,
        jwt_secret: Optional[str] = None,
    ) -> None:
        self.auth_required = (
            auth_required
            if auth_required is not None
            else _parse_bool_env(os.environ.get("AUTH_REQUIRED"), default=False)
        )
        self.api_token = (
            api_token if api_token is not None else os.environ.get("API_AUTH_TOKEN", "")
        ).strip()
        self.jwt_secret = (
            jwt_secret if jwt_secret is not None else os.environ.get("API_JWT_SECRET", "")
        ).strip()

    def verify(self, request: Request) -> None:
        if not self.auth_required:
            return
        auth_header = request.headers.get("authorization", "").strip()
        token = ""
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
        if not token:
            token = request.headers.get("x-api-key", "").strip()

        if not token:
            raise HTTPException(
                status_code=401,
                detail="Unauthorized: thiếu Bearer token hoặc X-API-Key",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if self.api_token and hmac.compare_digest(token, self.api_token):
            return
        if self.jwt_secret and verify_hs256_jwt(token, self.jwt_secret):
            return
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: API token không hợp lệ hoặc đã hết hạn",
            headers={"WWW-Authenticate": "Bearer"},
        )


def validate_uploaded_video_file(
    file_path: pathlib.Path,
    max_mb: float = 300.0,
    max_duration_sec: float = 900.0,
) -> Dict[str, Any]:
    """Validate uploaded file size, video stream integrity via ffprobe/OpenCV, and duration."""
    if not file_path.exists():
        raise HTTPException(status_code=400, detail="Không tìm thấy tệp video tải lên")
    size_mb = file_path.stat().st_size / (1024 * 1024)
    if size_mb > max_mb:
        raise HTTPException(
            status_code=413,
            detail=f"Dung lượng video ({size_mb:.1f} MB) vượt quá giới hạn {int(max_mb)} MB",
        )
    if file_path.stat().st_size < 16:
        raise HTTPException(status_code=422, detail="Tệp tải lên không phải video hợp lệ hoặc bị hỏng")

    width = 0
    height = 0
    duration_sec = 0.0
    codec_name = ""
    fps = 30.0
    frames = 0

    try:
        meta = probe_video_stream(file_path)
        width = int(meta.get("width") or 0)
        height = int(meta.get("height") or 0)
        duration_sec = float(meta.get("duration_sec") or 0.0)
        codec_name = str(meta.get("codec_name") or "")
    except Exception:
        cap = cv2.VideoCapture(str(file_path))
        if not cap.isOpened():
            raise HTTPException(status_code=422, detail="Tệp tải lên không phải video hợp lệ hoặc bị hỏng")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = (frames / max(1.0, fps)) if frames > 0 else 0.0
        cap.release()

    if width <= 0 or height <= 0:
        raise HTTPException(status_code=422, detail="Tệp tải lên không phải video hợp lệ hoặc bị hỏng")

    if duration_sec > max_duration_sec:
        raise HTTPException(
            status_code=413,
            detail=f"Độ dài video ({duration_sec:.1f}s) vượt quá giới hạn {int(max_duration_sec // 60)} phút ({int(max_duration_sec)}s)",
        )

    return {
        "width": width,
        "height": height,
        "duration_sec": round(duration_sec, 3),
        "codec_name": codec_name,
        "fps": fps,
        "frames": frames,
        "size_mb": round(size_mb, 3),
    }
