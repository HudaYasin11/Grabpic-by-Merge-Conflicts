from typing import Iterator

from app.core.security import validate_event_id

EXTS = {".jpg", ".jpeg", ".png"}


class S3Storage:
    """S3-compatible object storage backend (AWS S3, MinIO, R2, Supabase S3)."""

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        endpoint_url: str = "",
        region: str = "us-east-1",
        client=None,
    ) -> None:
        if not bucket:
            raise ValueError("S3_BUCKET must be configured when STORAGE_BACKEND=s3")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.region = region
        if client is not None:
            self._client = client
        else:
            try:
                import boto3
            except ImportError as exc:
                raise RuntimeError("Install boto3 to use STORAGE_BACKEND=s3") from exc
            kwargs = {"region_name": region}
            if endpoint_url:
                kwargs["endpoint_url"] = endpoint_url
            self._client = boto3.client("s3", **kwargs)

    def _event_prefix(self, event_id: str) -> str:
        validate_event_id(event_id)
        parts = [p for p in (self.prefix, event_id) if p]
        return "/".join(parts) + "/"

    def _key(self, rel_path: str, event_id: str) -> str:
        clean = rel_path.lstrip("/")
        if ".." in clean.split("/"):
            raise ValueError("path escapes storage root")
        return self._event_prefix(event_id) + clean

    def list_images(self, event_id: str = "default") -> Iterator[str]:
        eprefix = self._event_prefix(event_id)
        paginator = self._client.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=eprefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if not key.startswith(eprefix):
                    continue
                rel = key[len(eprefix):]
                dot = rel.rfind(".")
                if dot != -1 and rel[dot:].lower() in EXTS:
                    keys.append(rel)
        for rel in sorted(keys):
            yield rel

    def read(self, rel_path: str, event_id: str = "default") -> bytes:
        resp = self._client.get_object(Bucket=self.bucket, Key=self._key(rel_path, event_id))
        return resp["Body"].read()

    def write(self, rel_path: str, data: bytes, event_id: str = "default") -> str:
        clean = rel_path.replace("\\", "/").lstrip("/")
        if not clean or ".." in clean.split("/"):
            raise ValueError("path escapes storage root")
        self._client.put_object(Bucket=self.bucket, Key=self._key(clean, event_id), Body=data)
        return clean

    def abspath(self, rel_path: str, event_id: str = "default") -> str | None:
        return None

    def presigned_url(self, rel_path: str, event_id: str = "default", expires_in: int = 3600) -> str | None:
        return self._client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": self._key(rel_path, event_id)},
            ExpiresIn=expires_in,
        )
