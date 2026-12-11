import uuid
from collections import defaultdict
from typing import Iterable

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Face, ImageFace


def assign_identity(
    db: Session,
    embedding: np.ndarray,
    exclude: Iterable[uuid.UUID],
    threshold: float,
    event_id: str = "default",
) -> uuid.UUID:
    """Reuse the identity of the nearest stored face in the same event if similar enough, else mint a new one.

    `exclude` holds identities already used by other faces of the same image, because two
    faces in one photo are assumed to be different people.
    """
    dist = Face.embedding.cosine_distance(embedding.tolist())
    stmt = (
        select(Face.identity_id, dist.label("d"))
        .where(Face.event_id == event_id, Face.identity_id.is_not(None))
    )
    exclude = list(exclude)
    if exclude:
        stmt = stmt.where(Face.identity_id.not_in(exclude))
    row = db.execute(stmt.order_by(dist).limit(1)).first()
    if row is not None and 1.0 - float(row.d) >= threshold:
        return row.identity_id
    return uuid.uuid4()


def _exact_constrained_cluster(
    x: np.ndarray,
    face_imgs: list[set[uuid.UUID]],
    cluster_threshold: float,
) -> list[list[int]]:
    """Average-linkage agglomerative clustering that never merges two faces from the same image."""
    n = x.shape[0]
    sim = (x @ x.T).astype(np.float64)
    np.fill_diagonal(sim, -np.inf)

    cluster_imgs = [set(s) for s in face_imgs]
    for i in range(n):
        if not cluster_imgs[i]:
            continue
        for j in range(i + 1, n):
            if cluster_imgs[i] & cluster_imgs[j]:
                sim[i, j] = -np.inf
                sim[j, i] = -np.inf

    sizes = np.ones(n, dtype=np.int64)
    clusters: list[list[int]] = [[i] for i in range(n)]

    while True:
        idx = int(np.argmax(sim))
        i, j = divmod(idx, n)
        best = sim[i, j]
        if not np.isfinite(best) or best < cluster_threshold:
            break
        if i > j:
            i, j = j, i
        ni, nj = sizes[i], sizes[j]
        clusters[i].extend(clusters[j])
        clusters[j] = []
        cluster_imgs[i] |= cluster_imgs[j]
        sizes[i] = ni + nj

        # Lance-Williams average linkage; -inf propagates cannot-link constraints automatically
        new_row = (ni * sim[i, :] + nj * sim[j, :]) / (ni + nj)
        sim[i, :] = new_row
        sim[:, i] = new_row
        sim[i, i] = -np.inf
        sim[j, :] = -np.inf
        sim[:, j] = -np.inf

    return [c for c in clusters if c]


def _scalable_constrained_cluster(
    x: np.ndarray,
    face_imgs: list[set[uuid.UUID]],
    cluster_threshold: float,
) -> list[list[int]]:
    """O(N * C) memory-bounded centroid clustering for large events, preserving same-image constraint."""
    sums: list[np.ndarray] = []
    centroids: list[np.ndarray] = []
    cluster_imgs: list[set[uuid.UUID]] = []
    clusters: list[list[int]] = []

    for i in range(x.shape[0]):
        vec = x[i]
        imgs = face_imgs[i]
        best_c = -1
        best_sim = cluster_threshold
        if centroids:
            sims = np.asarray(centroids) @ vec
            for c_idx in np.argsort(sims)[::-1]:
                s = float(sims[c_idx])
                if s < best_sim:
                    break
                if cluster_imgs[c_idx] & imgs:
                    continue
                best_c = int(c_idx)
                best_sim = s
                break
        if best_c == -1:
            sums.append(vec.copy())
            centroids.append(vec.copy())
            cluster_imgs.append(set(imgs))
            clusters.append([i])
        else:
            sums[best_c] += vec
            norm = float(np.linalg.norm(sums[best_c]))
            centroids[best_c] = (sums[best_c] / norm) if norm > 0 else sums[best_c]
            cluster_imgs[best_c] |= imgs
            clusters[best_c].append(i)
    return clusters


def rebuild_identities(
    db: Session,
    cluster_threshold: float,
    event_id: str = "default",
    max_exact_faces: int | None = None,
) -> int:
    """Global re-clustering within an event, enforcing same-image separation. Returns identity count."""
    if max_exact_faces is None:
        max_exact_faces = get_settings().max_exact_cluster_faces

    rows = db.execute(select(Face.id, Face.embedding).where(Face.event_id == event_id)).all()
    if not rows:
        return 0

    img_rows = db.execute(
        select(ImageFace.face_id, ImageFace.image_id)
        .join(Face, Face.id == ImageFace.face_id)
        .where(Face.event_id == event_id)
    ).all()
    img_map: dict[uuid.UUID, set[uuid.UUID]] = defaultdict(set)
    for fid, iid in img_rows:
        img_map[fid].add(iid)

    ids = [r.id for r in rows]
    face_imgs = [img_map[fid] for fid in ids]

    if len(rows) == 1:
        clusters = [[0]]
    else:
        x = np.vstack([np.asarray(r.embedding, dtype=np.float32) for r in rows])
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.maximum(norms, 1e-12)
        if len(rows) <= max_exact_faces:
            clusters = _exact_constrained_cluster(x, face_imgs, cluster_threshold)
        else:
            clusters = _scalable_constrained_cluster(x, face_imgs, cluster_threshold)

    updates = []
    for group in clusters:
        ident = uuid.uuid4()
        for idx in group:
            updates.append({"id": ids[idx], "identity_id": ident})

    db.execute(update(Face), updates)
    db.commit()
    return len(clusters)
