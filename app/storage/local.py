from pathlib import Path
from typing import Iterator

from app.core.config import Settings, get_settings
from app.core.security import validate_event_id

EXTS = {".jpg", ".jpeg", ".png"}


class LocalStorage:
    def __init__(self, root: str, default_event_id: str = "default"):
        self.root = Path(root)
        self.default_event_id = default_event_id

    def _event_root(self, event_id: str = "default") -> Path:
        validate_event_id(event_id)
        if event_id == self.default_event_id:
            return self.root
        base = self.root.resolve()
        sub = (self.root / event_id).resolve()
        if base not in sub.parents:
            raise ValueError("event path escapes storage root")
        return sub

    def list_images(self, event_id: str = "default") -> Iterator[str]:
        eroot = self._event_root(event_id)
        if not eroot.exists():
            return
        for p in sorted(eroot.rglob("*")):
            if p.is_file() and p.suffix.lower() in EXTS:
                yield p.relative_to(eroot).as_posix()

    def read(self, rel_path: str, event_id: str = "default") -> bytes:
        return self.abspath_obj(rel_path, event_id).read_bytes()

    def write(self, rel_path: str, data: bytes, event_id: str = "default") -> str:
        clean = rel_path.replace("\\", "/").lstrip("/")
        if not clean or ".." in clean.split("/"):
            raise ValueError("path escapes storage root")
        target = self.abspath_obj(clean, event_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return clean

    def abspath_obj(self, rel_path: str, event_id: str = "default") -> Path:
        eroot = self._event_root(event_id).resolve()
        full = (eroot / rel_path).resolve()
        if eroot not in full.parents:
            raise ValueError("path escapes storage root")
        return full

    def abspath(self, rel_path: str, event_id: str = "default") -> str | None:
        return str(self.abspath_obj(rel_path, event_id))

    def presigned_url(self, rel_path: str, event_id: str = "default", expires_in: int = 3600) -> str | None:
        return None


def build_storage(settings: Settings | None = None):
    s = settings or get_settings()
    if s.storage_backend == "s3":
        from app.storage.s3 import S3Storage

        return S3Storage(
            bucket=s.s3_bucket,
            prefix=s.s3_prefix,
            endpoint_url=s.s3_endpoint_url,
            region=s.s3_region,
        )
    return LocalStorage(s.photos_dir, default_event_id=s.default_event_id)


def get_storage():
    return build_storage()
