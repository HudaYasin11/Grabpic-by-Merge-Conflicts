# Architecture

## Flow
```mermaid
flowchart LR
  P[photos / S3 event folder] --> I[Ingest: sha256 dedupe, EXIF fix, quality gate]
  I --> D[InsightFace: detect + embed + optional keyed protection]
  D --> DB[(PostgreSQL + pgvector)]
  S[Selfie upload] --> API[FastAPI + rate limit + auth]
  API --> E[InsightFace embed, in memory]
  E --> Q[pgvector cosine top-K per event_id]
  Q --> DB
  Q --> T{similarity >= threshold?}
  T -- yes --> G[group by identity, distinct signed image URLs]
  T -- no --> N[no_match]
```

## Schema
```mermaid
erDiagram
  images ||--o{ image_faces : has
  faces  ||--o{ image_faces : in
  images { uuid id PK  varchar event_id  text path  char sha256  int width  int height  text status  text error }
  faces  { uuid id PK  varchar event_id  vector512 embedding  bytea embedding_enc  jsonb bbox  real det_score  uuid identity_id }
  image_faces { uuid image_id PK_FK  uuid face_id PK_FK }
```
A detected face belongs to the photo and `event_id` it was found in. The true many-to-many is **image <-> identity** within each `event_id`: `faces.identity_id` groups faces of the same person, and `image_faces` links faces to images. `(event_id, sha256)` is unique on `images` so events are isolated.

## Ingest sequence
walk event folder -> sha256 (skip if known in event) -> decode + EXIF transpose -> detect/embed -> filter by `min_det_score` AND `min_face_px` -> optional keyed orthogonal projection (`Face.embedding`) + authenticated encryption (`Face.embedding_enc`) -> insert image -> for each face: nearest stored face in event `>= CLUSTER_THRESHOLD` ? reuse identity : new identity (same-image identities excluded) -> insert face + mapping -> commit per image.

## Selfie search sequence
rate limit -> validate `event_id` -> decode (in memory) -> detect -> 0 faces: `no_face_detected` -> largest face -> quality gate (`min_det_score`, `min_face_px`): `low_quality` -> apply same keyed projection -> `ORDER BY embedding <=> q WHERE event_id = :ev LIMIT TOP_K` -> keep similarity `>= MATCH_THRESHOLD` -> none: `no_match` -> group by identity -> distinct images + signed `/images/{id}/file?token=...` URLs.

## Decisions and tradeoffs
- **pgvector over FAISS/Milvus:** one datastore for relational data and vectors; ample at this scale.
- **Identity clustering:** incremental at ingest (fast, order-dependent), plus `/cluster/rebuild` using constrained average-linkage clustering (with a scalable centroid fallback above `MAX_EXACT_CLUSTER_FACES`) that enforces same-image separation and bulk SQL updates.
- **Biometric protection:** when `EMBEDDING_KEY` is set, `Face.embedding` stores a keyed orthogonal projection (preserving cosine similarity and HNSW indexing while preventing raw feature inversion) and `Face.embedding_enc` stores an HMAC-authenticated encrypted copy of the raw vector.
- **Security & storage:** `ADMIN_API_KEY` protects `/ingest`, `/cluster/rebuild`, and `DELETE /faces/{id}`; `SIGNING_SECRET` enables expiring HMAC URLs for `/images/{id}/file` and `/images/export`; sliding-window rate limits guard API endpoints; `STORAGE_BACKEND` supports `local` or `s3`.
