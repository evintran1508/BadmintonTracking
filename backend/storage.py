from __future__ import annotations
import mimetypes
import os
import pathlib
import shutil
from typing import Optional, Tuple


class StorageBackend:
    """Abstract storage interface supporting local disk and S3-compatible MinIO."""

    backend_name: str = "base"

    def put_file(self, key: str, local_path: pathlib.Path, content_type: Optional[str] = None) -> str:
        raise NotImplementedError

    def put_bytes(self, key: str, data: bytes, content_type: Optional[str] = None) -> str:
        raise NotImplementedError

    def get_bytes(self, ref: str) -> bytes:
        raise NotImplementedError

    def resolve_local_path(self, ref: str) -> Optional[pathlib.Path]:
        raise NotImplementedError

    def exists(self, ref: str) -> bool:
        raise NotImplementedError

    def delete(self, ref: str) -> None:
        raise NotImplementedError

    def delete_prefix(self, prefix: str) -> None:
        raise NotImplementedError

    def ping(self) -> Tuple[bool, str]:
        raise NotImplementedError


class LocalStorageBackend(StorageBackend):
    """Local filesystem storage backend compatible with existing paths and tests."""

    backend_name = "local"

    def __init__(self, base_dir: pathlib.Path) -> None:
        self.base_dir = pathlib.Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _to_path(self, ref_or_key: str) -> pathlib.Path:
        p = pathlib.Path(ref_or_key)
        if p.is_absolute():
            return p
        return self.base_dir / ref_or_key.lstrip("/\\")

    def put_file(self, key: str, local_path: pathlib.Path, content_type: Optional[str] = None) -> str:
        dest = self._to_path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            same = local_path.resolve() == dest.resolve()
        except Exception:
            same = False
        if not same:
            shutil.copy2(str(local_path), str(dest))
        return str(dest)

    def put_bytes(self, key: str, data: bytes, content_type: Optional[str] = None) -> str:
        dest = self._to_path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return str(dest)

    def get_bytes(self, ref: str) -> bytes:
        return self._to_path(ref).read_bytes()

    def resolve_local_path(self, ref: str) -> Optional[pathlib.Path]:
        if not ref:
            return None
        p = self._to_path(ref)
        return p if p.exists() else None

    def exists(self, ref: str) -> bool:
        if not ref:
            return False
        return self._to_path(ref).exists()

    def delete(self, ref: str) -> None:
        if not ref:
            return
        p = self._to_path(ref)
        p.unlink(missing_ok=True)
        if p.parent.exists() and p.parent != self.base_dir:
            try:
                p.parent.rmdir()
            except OSError:
                pass

    def delete_prefix(self, prefix: str) -> None:
        target = self._to_path(prefix)
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.is_file():
            target.unlink(missing_ok=True)

    def ping(self) -> Tuple[bool, str]:
        try:
            self.base_dir.mkdir(parents=True, exist_ok=True)
            return True, "local"
        except Exception as exc:
            return False, str(exc)


class S3StorageBackend(StorageBackend):
    """S3-compatible object storage (MinIO / AWS S3 / R2) with local read cache."""

    backend_name = "s3"

    def __init__(
        self,
        endpoint_url: str,
        access_key: str,
        secret_key: str,
        bucket: str = "smashlog",
        region: str = "us-east-1",
        cache_dir: Optional[pathlib.Path] = None,
        s3_client: object = None,
    ) -> None:
        self.endpoint_url = endpoint_url.strip()
        self.bucket = bucket.strip() or "smashlog"
        self.region = region.strip() or "us-east-1"
        self.cache_dir = pathlib.Path(cache_dir) if cache_dir else pathlib.Path("out/s3_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if s3_client is not None:
            self._client: object = s3_client
        else:
            import boto3

            self._client = boto3.client(
                "s3",
                endpoint_url=self.endpoint_url,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                region_name=self.region,
            )
            self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        try:
            self._client.head_bucket(Bucket=self.bucket)  # type: ignore[attr-defined]
        except Exception:
            try:
                self._client.create_bucket(Bucket=self.bucket)  # type: ignore[attr-defined]
            except Exception:
                pass

    def _normalize_key(self, ref_or_key: str) -> str:
        prefix = f"s3://{self.bucket}/"
        if ref_or_key.startswith(prefix):
            return ref_or_key[len(prefix) :]
        if ref_or_key.startswith("s3://"):
            parts = ref_or_key[5:].split("/", 1)
            return parts[1] if len(parts) > 1 else ""
        return ref_or_key.replace("\\", "/").lstrip("/")

    def _ref(self, key: str) -> str:
        clean = self._normalize_key(key)
        return f"s3://{self.bucket}/{clean}"

    def put_file(self, key: str, local_path: pathlib.Path, content_type: Optional[str] = None) -> str:
        clean_key = self._normalize_key(key)
        ctype = content_type or mimetypes.guess_type(str(local_path))[0] or "application/octet-stream"
        self._client.upload_file(  # type: ignore[attr-defined]
            str(local_path),
            self.bucket,
            clean_key,
            ExtraArgs={"ContentType": ctype},
        )
        return self._ref(clean_key)

    def put_bytes(self, key: str, data: bytes, content_type: Optional[str] = None) -> str:
        clean_key = self._normalize_key(key)
        ctype = content_type or mimetypes.guess_type(clean_key)[0] or "application/octet-stream"
        self._client.put_object(  # type: ignore[attr-defined]
            Bucket=self.bucket,
            Key=clean_key,
            Body=data,
            ContentType=ctype,
        )
        return self._ref(clean_key)

    def get_bytes(self, ref: str) -> bytes:
        clean_key = self._normalize_key(ref)
        resp = self._client.get_object(Bucket=self.bucket, Key=clean_key)  # type: ignore[attr-defined]
        body = resp["Body"]
        return body.read() if hasattr(body, "read") else bytes(body)

    def resolve_local_path(self, ref: str) -> Optional[pathlib.Path]:
        if not ref:
            return None
        if not ref.startswith("s3://"):
            p = pathlib.Path(ref)
            return p if p.exists() else None
        clean_key = self._normalize_key(ref)
        local_dest = self.cache_dir / clean_key
        if local_dest.exists() and local_dest.stat().st_size > 0:
            return local_dest
        try:
            local_dest.parent.mkdir(parents=True, exist_ok=True)
            data = self.get_bytes(ref)
            local_dest.write_bytes(data)
            return local_dest
        except Exception:
            return None

    def exists(self, ref: str) -> bool:
        if not ref:
            return False
        if not ref.startswith("s3://"):
            return pathlib.Path(ref).exists()
        clean_key = self._normalize_key(ref)
        try:
            self._client.head_object(Bucket=self.bucket, Key=clean_key)  # type: ignore[attr-defined]
            return True
        except Exception:
            return False

    def delete(self, ref: str) -> None:
        if not ref:
            return
        if not ref.startswith("s3://"):
            pathlib.Path(ref).unlink(missing_ok=True)
            return
        clean_key = self._normalize_key(ref)
        try:
            self._client.delete_object(Bucket=self.bucket, Key=clean_key)  # type: ignore[attr-defined]
        except Exception:
            pass
        (self.cache_dir / clean_key).unlink(missing_ok=True)

    def delete_prefix(self, prefix: str) -> None:
        clean_prefix = self._normalize_key(prefix)
        try:
            resp = self._client.list_objects_v2(Bucket=self.bucket, Prefix=clean_prefix)  # type: ignore[attr-defined]
            objs = [{"Key": o["Key"]} for o in (resp.get("Contents") or [])]
            if objs:
                self._client.delete_objects(Bucket=self.bucket, Delete={"Objects": objs})  # type: ignore[attr-defined]
        except Exception:
            pass
        cached = self.cache_dir / clean_prefix
        if cached.is_dir():
            shutil.rmtree(cached, ignore_errors=True)

    def ping(self) -> Tuple[bool, str]:
        try:
            self._client.head_bucket(Bucket=self.bucket)  # type: ignore[attr-defined]
            return True, f"s3:{self.bucket}"
        except Exception as exc:
            return False, str(exc)


def create_storage_backend(
    base_dir: pathlib.Path,
    object_storage_url: Optional[str] = None,
) -> StorageBackend:
    """Create S3StorageBackend when OBJECT_STORAGE_URL is configured, else LocalStorageBackend."""
    endpoint = (
        object_storage_url
        if object_storage_url is not None
        else os.environ.get("OBJECT_STORAGE_URL", "")
    ).strip()
    if endpoint:
        return S3StorageBackend(
            endpoint_url=endpoint,
            access_key=os.environ.get("OBJECT_STORAGE_ACCESS_KEY", "minioadmin"),
            secret_key=os.environ.get("OBJECT_STORAGE_SECRET_KEY", "minioadmin"),
            bucket=os.environ.get("OBJECT_STORAGE_BUCKET", "smashlog"),
            region=os.environ.get("OBJECT_STORAGE_REGION", "us-east-1"),
            cache_dir=pathlib.Path(base_dir) / "_s3_cache",
        )
    return LocalStorageBackend(base_dir)
