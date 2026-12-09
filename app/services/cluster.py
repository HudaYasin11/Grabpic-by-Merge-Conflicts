import uuid
from typing import Iterable

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.db.models import Face


def assign_identity(db: Session, embedding: np.ndarray, exclude: Iterable[uuid.UUID], threshold: float) -> uuid.UUID:
    """Reuse the identity of the nearest stored face if similar enough, else mint a new one.

    `exclude` holds identities already used by other faces of the same image, because two
    faces in one photo are assumed to be different people.
    """
    dist = Face.embedding.cosine_distance(embedding.tolist())
    stmt = select(Face.identity_id, dist.label("d")).where(Face.identity_id.is_not(None))
    exclude = list(exclude)
    if exclude:
        stmt = stmt.where(Face.identity_id.not_in(exclude))
    row = db.execute(stmt.order_by(dist).limit(1)).first()
    if row is not None and 1.0 - float(row.d) >= threshold:
        return row.identity_id
    return uuid.uuid4()


def rebuild_identities(db: Session, cluster_threshold: float) -> int:
    """Global agglomerative re-clustering (average linkage, cosine). Returns identity count.

    Known simplification: does not forbid merging two faces from the same image.
    """
    from sklearn.cluster import AgglomerativeClustering

    rows = db.execute(select(Face.id, Face.embedding)).all()
    if not rows:
        return 0
    ids = [r.id for r in rows]
    if len(rows) == 1:
        labels = np.array([0])
    else:
        x = np.vstack([np.asarray(r.embedding, dtype=np.float32) for r in rows])
        labels = AgglomerativeClustering(
            n_clusters=None, metric="cosine", linkage="average",
            distance_threshold=1.0 - cluster_threshold,
        ).fit_predict(x)
    label_to_identity = {int(l): uuid.uuid4() for l in set(labels.tolist())}
    for face_id, label in zip(ids, labels.tolist()):
        db.execute(update(Face).where(Face.id == face_id).values(identity_id=label_to_identity[int(label)]))
    db.commit()
    return len(label_to_identity)
