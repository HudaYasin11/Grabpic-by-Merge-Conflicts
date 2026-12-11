import uuid
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Face, Image, ImageFace


@dataclass
class Match:
    face_id: uuid.UUID
    identity_id: uuid.UUID | None
    confidence: float
    image_ids: list[uuid.UUID]


def images_for_identity(db: Session, identity_id: uuid.UUID, event_id: str | None = None) -> list[Image]:
    stmt = (
        select(Image).distinct()
        .join(ImageFace, ImageFace.image_id == Image.id)
        .join(Face, Face.id == ImageFace.face_id)
        .where(Face.identity_id == identity_id)
    )
    if event_id is not None:
        stmt = stmt.where(Image.event_id == event_id, Face.event_id == event_id)
    return list(db.execute(stmt.order_by(Image.path)).scalars())


def images_for_face(db: Session, face_id: uuid.UUID, event_id: str | None = None) -> list[Image]:
    stmt = (
        select(Image).distinct()
        .join(ImageFace, ImageFace.image_id == Image.id)
        .where(ImageFace.face_id == face_id)
    )
    if event_id is not None:
        stmt = stmt.where(Image.event_id == event_id)
    return list(db.execute(stmt.order_by(Image.path)).scalars())


def find_matches(
    db: Session,
    embedding: np.ndarray,
    threshold: float,
    top_k: int,
    event_id: str = "default",
) -> list[Match]:
    """Event-scoped face-level ANN -> threshold -> group by identity -> distinct images over ALL faces of identity."""
    dist = Face.embedding.cosine_distance(embedding.tolist())
    stmt = (
        select(Face.id, Face.identity_id, dist.label("d"))
        .where(Face.event_id == event_id)
        .order_by(dist)
        .limit(top_k)
    )
    rows = db.execute(stmt).all()

    groups: dict[tuple, tuple[uuid.UUID, uuid.UUID | None, float]] = {}
    for r in rows:
        sim = 1.0 - float(r.d)
        if sim < threshold:
            continue
        key = ("i", r.identity_id) if r.identity_id else ("f", r.id)
        if key not in groups or sim > groups[key][2]:
            groups[key] = (r.id, r.identity_id, sim)

    matches = []
    for face_id, identity_id, sim in groups.values():
        imgs = (
            images_for_identity(db, identity_id, event_id=event_id)
            if identity_id
            else images_for_face(db, face_id, event_id=event_id)
        )
        matches.append(Match(face_id, identity_id, round(sim, 4), [i.id for i in imgs]))
    matches.sort(key=lambda m: m.confidence, reverse=True)
    return matches
