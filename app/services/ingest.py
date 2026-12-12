import gc
import hashlib
import io
import logging
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import encrypt_embedding_bytes, protect_embedding
from app.db.models import Face, Image, ImageFace
from app.services.cluster import assign_identity

log = logging.getLogger("grabpic.ingest")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass
class IngestStats:
    event_id: str = "default"
    new: int = 0
    skipped: int = 0
    skipped_non_images: int = 0
    no_faces: int = 0
    failed: int = 0
    faces_detected: int = 0
    identities: int = 0
    duration_sec: float = 0.0
    errors: list[str] = field(default_factory=list)


def sanitize_rel_path(name: str) -> str:
    """Normalize an uploaded/imported relative path and reject traversal."""
    normalized = name.replace("\\", "/").strip("/")
    parts = [p for p in PurePosixPath(normalized).parts if p not in ("", ".", "/")]
    if not parts or any(p == ".." or ":" in p for p in parts):
        raise ValueError(f"Unsafe file path: {name!r}")
    return "/".join(parts)


def unpack_uploaded_items(
    raw_items: Iterable[tuple[str, bytes]],
    max_file_bytes: int,
    max_files: int,
) -> list[tuple[str, bytes]]:
    """Expand uploaded images and .zip archives into validated (rel_path, bytes) pairs."""
    out: list[tuple[str, bytes]] = []
    for raw_name, data in raw_items:
        safe = sanitize_rel_path(raw_name)
        ext = PurePosixPath(safe).suffix.lower()
        if ext == ".zip":
            if len(data) > max_file_bytes * max(1, min(max_files, 20)):
                raise ValueError(f"ZIP archive {safe} exceeds allowed upload size")
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    inner = sanitize_rel_path(info.filename)
                    if inner.startswith("__MACOSX/") or PurePosixPath(inner).name.startswith("._"):
                        continue
                    if PurePosixPath(inner).suffix.lower() not in IMAGE_EXTS:
                        continue
                    if info.file_size > max_file_bytes:
                        raise ValueError(f"{inner} in {safe} exceeds {max_file_bytes // (1024 * 1024)} MB limit")
                    if len(out) >= max_files:
                        raise ValueError(f"Too many files (limit {max_files})")
                    entry_bytes = zf.read(info)
                    if len(entry_bytes) > max_file_bytes:
                        raise ValueError(f"{inner} in {safe} exceeds size limit")
                    out.append((inner, entry_bytes))
        elif ext in IMAGE_EXTS:
            if len(data) > max_file_bytes:
                raise ValueError(f"{safe} exceeds {max_file_bytes // (1024 * 1024)} MB limit")
            if len(out) >= max_files:
                raise ValueError(f"Too many files (limit {max_files})")
            out.append((safe, data))
    out.sort(key=lambda item: item[0].lower())
    return out


def _record_failure(db: Session, event_id: str, rel: str, sha: str | None, exc: Exception) -> None:
    if sha is None:
        return
    try:
        db.add(Image(id=uuid.uuid4(), event_id=event_id, path=rel, sha256=sha, status="failed", error=str(exc)[:500]))
        db.commit()
    except Exception:  # e.g. same-content duplicate already recorded
        db.rollback()


def _ingest_image_bytes(
    db: Session,
    engine,
    event_id: str,
    rel: str,
    data: bytes,
    settings: Settings,
    stats: IngestStats,
    storage=None,
    write_to_storage: bool = False,
) -> None:
    sha: str | None = None
    try:
        sha = hashlib.sha256(data).hexdigest()
        existing = db.execute(
            select(Image).where(Image.event_id == event_id, Image.sha256 == sha)
        ).scalar_one_or_none()
        if existing is not None and existing.status != "failed":
            if write_to_storage and storage is not None:
                local_path = storage.abspath(existing.path, event_id)
                if local_path is not None and not Path(local_path).is_file():
                    storage.write(existing.path, data, event_id)
            stats.skipped += 1
            return
        if existing is not None:  # retry previously failed file
            db.delete(existing)
            db.flush()

        if write_to_storage and storage is not None:
            rel = storage.write(rel, data, event_id)

        result = engine.analyze(data)
        faces = [
            f for f in result.faces
            if f.det_score >= settings.min_det_score and f.face_px >= settings.min_face_px
        ]
        img = Image(
            id=uuid.uuid4(), event_id=event_id, path=rel, sha256=sha,
            width=result.width, height=result.height,
            status="processed" if faces else "no_faces",
        )
        db.add(img)
        db.flush()
        used: set[uuid.UUID] = set()
        for f in faces:
            face_id = uuid.uuid4()
            stored_emb = protect_embedding(f.embedding, settings.embedding_key)
            enc_blob = encrypt_embedding_bytes(f.embedding, settings.embedding_key, aad=face_id.bytes)
            identity = assign_identity(db, stored_emb, used, settings.cluster_threshold, event_id=event_id)
            used.add(identity)
            face = Face(
                id=face_id,
                event_id=event_id,
                embedding=stored_emb.tolist(),
                embedding_enc=enc_blob,
                bbox=dict(zip(("x1", "y1", "x2", "y2"), map(float, f.bbox))),
                det_score=f.det_score,
                identity_id=identity,
            )
            db.add(face)
            db.flush()
            db.add(ImageFace(image_id=img.id, face_id=face.id))
        db.commit()
        stats.new += 1
        stats.faces_detected += len(faces)
        if not faces:
            stats.no_faces += 1
    except Exception as exc:  # one bad file must never abort the batch
        db.rollback()
        log.warning("ingest failed for %s: %s", rel, exc)
        stats.failed += 1
        stats.errors.append(f"{rel}: {exc}")
        _record_failure(db, event_id, rel, sha, exc)


def ingest_folder(
    db: Session,
    engine,
    storage,
    settings: Settings | None = None,
    event_id: str = "default",
) -> IngestStats:
    """Idempotent, crash-tolerant ingest scoped to `event_id`. Commits per image."""
    settings = settings or get_settings()
    stats = IngestStats(event_id=event_id)
    t0 = time.time()
    for rel in storage.list_images(event_id):
        try:
            data = storage.read(rel, event_id)
        except Exception as exc:
            log.warning("failed reading %s: %s", rel, exc)
            stats.failed += 1
            stats.errors.append(f"{rel}: {exc}")
            continue
        _ingest_image_bytes(db, engine, event_id, rel, data, settings, stats)
    stats.identities = db.execute(
        select(func.count(func.distinct(Face.identity_id))).where(Face.event_id == event_id)
    ).scalar_one()
    stats.duration_sec = round(time.time() - t0, 3)
    return stats


def ingest_items(
    db: Session,
    engine,
    storage,
    items: Iterable[tuple[str, bytes]],
    settings: Settings | None = None,
    event_id: str = "default",
    on_progress=None,
) -> IngestStats:
    """Persist uploaded/imported image bytes into storage and ingest them into `event_id`."""
    settings = settings or get_settings()
    stats = IngestStats(event_id=event_id)
    t0 = time.time()
    for idx, (rel, data) in enumerate(items, start=1):
        if on_progress is not None:
            on_progress(idx, rel, stats)
        _ingest_image_bytes(
            db, engine, event_id, rel, data, settings, stats,
            storage=storage, write_to_storage=True,
        )
        del data
        gc.collect()
    stats.identities = db.execute(
        select(func.count(func.distinct(Face.identity_id))).where(Face.event_id == event_id)
    ).scalar_one()
    stats.duration_sec = round(time.time() - t0, 3)
    return stats


if __name__ == "__main__":
    from app.db.session import SessionLocal
    from app.services.face_engine import get_engine
    from app.storage.local import build_storage

    logging.basicConfig(level=logging.INFO)
    s = get_settings()
    with SessionLocal() as session:
        print(ingest_folder(session, get_engine(), build_storage(s), s, event_id=s.default_event_id))
