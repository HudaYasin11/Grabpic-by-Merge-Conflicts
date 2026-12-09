from pathlib import Path
from typing import Iterator

from app.core.config import get_settings

EXTS = {".jpg", ".jpeg", ".png"}


class LocalStorage:
    def __init__(self, root: str):
        self.root = Path(root)

    def list_images(self) -> Iterator[str]:
        if not self.root.exists():
            return
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and p.suffix.lower() in EXTS:
                yield p.relative_to(self.root).as_posix()

    def read(self, rel_path: str) -> bytes:
        return self.abspath_obj(rel_path).read_bytes()

    def abspath_obj(self, rel_path: str) -> Path:
        full = (self.root / rel_path).resolve()
        if self.root.resolve() not in full.parents:
            raise ValueError("path escapes storage root")
        return full

    def abspath(self, rel_path: str) -> str:
        return str(self.abspath_obj(rel_path))


def get_storage() -> LocalStorage:
    return LocalStorage(get_settings().photos_dir)
