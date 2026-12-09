import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import Face, Image, ImageFace
from app.services.cluster import assign_identity

log = logging.getLogger("grabpic.ingest")


@dataclass
class IngestStats:
    new: int = 0
    skipped: int = 0
    no_faces: int = 0
    failed: int = 0
    faces_detected: int = 0
    identities: int = 0
    duration_sec: float = 0.0
    errors: list[str] = field(default_factory=list)


def _record_failure(db: Session, rel: str, sha: str | None, exc: Exception) -> None:
    if sha is None:
        return
    try:
        db.add(Image(id=uuid.uuid4(), path=rel, sha256=sha, status="failed", error=str(exc)[:500]))
        db.commit()
    except Exception:  # e.g. same-content duplicate already recorded
        db.rollback()


def ingest_folder(db: Session, engine, storage, settings: Settings | None = None) -> IngestStats:
    """Idempotent, crash-tolerant ingest. Commits per image."""
    settings = settings or get_settings()
    stats = IngestStats()
    t0 = time.time()
    for rel in storage.list_images():
        sha: str | None = None
        try:
            data = storage.read(rel)
            sha = hashlib.sha256(data).hexdigest()
            existing = db.execute(select(Image).where(Image.sha256 == sha)).scalar_one_or_none()
            if existing is not None and existing.status != "failed":
                stats.skipped += 1
                continue
            if existing is not None:  # retry previously failed file
                db.delete(existing)
                db.flush()

            result = engine.analyze(data)
            faces = [f for f in result.faces if f.det_score >= settings.min_det_score]
            img = Image(
                id=uuid.uuid4(), path=rel, sha256=sha, width=result.width, height=result.height,
                status="processed" if faces else "no_faces",
            )
            db.add(img)
            db.flush()
            used: set[uuid.UUID] = set()
            for f in faces:
                identity = assign_identity(db, f.embedding, used, settings.cluster_threshold)
                used.add(identity)
                face = Face(
                    id=uuid.uuid4(), embedding=f.embedding.tolist(),
                    bbox=dict(zip(("x1", "y1", "x2", "y2"), map(float, f.bbox))),
                    det_score=f.det_score, identity_id=identity,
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
            _record_failure(db, rel, sha, exc)
    stats.identities = db.execute(select(func.count(func.distinct(Face.identity_id)))).scalar_one()
    stats.duration_sec = round(time.time() - t0, 3)
    return stats


if __name__ == "__main__":
    from app.db.session import SessionLocal
    from app.services.face_engine import get_engine
    from app.storage.local import get_storage

    logging.basicConfig(level=logging.INFO)
    with SessionLocal() as session:
        print(ingest_folder(session, get_engine(), get_storage()))
