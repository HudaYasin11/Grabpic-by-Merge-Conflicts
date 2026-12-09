# Architecture

## Flow
```mermaid
flowchart LR
  P[photos folder] --> I[Ingest: sha256 dedupe, EXIF fix]
  I --> D[InsightFace: detect + embed]
  D --> DB[(PostgreSQL + pgvector)]
  S[Selfie upload] --> API[FastAPI]
  API --> E[InsightFace embed, in memory]
  E --> Q[pgvector cosine top-K]
  Q --> DB
  Q --> T{similarity >= threshold?}
  T -- yes --> G[group by identity, distinct images]
  T -- no --> N[no_match]
```

## Schema
```mermaid
erDiagram
  images ||--o{ image_faces : has
  faces  ||--o{ image_faces : in
  images { uuid id PK  text path  char sha256 UK  int width  int height  text status  text error }
  faces  { uuid id PK  vector512 embedding  jsonb bbox  real det_score  uuid identity_id }
  image_faces { uuid image_id PK_FK  uuid face_id PK_FK }
```
A detected face belongs to the photo it was found in. The true many-to-many is **image <-> identity**:
`faces.identity_id` groups faces of the same person, and `image_faces` links faces to images, so one person
reaches many images and one image reaches many people.

## Ingest sequence
walk folder -> sha256 (skip if known) -> decode + EXIF transpose -> detect/embed -> insert image -> for each face:
nearest stored face >= CLUSTER_THRESHOLD ? reuse identity : new identity (identities already used in this
image are excluded) -> insert face + mapping -> commit per image. Any exception marks the image `failed` and the batch continues.

## Selfie search sequence
decode (in memory) -> detect -> 0 faces: `no_face_detected` -> largest face -> quality gate: `low_quality` ->
`ORDER BY embedding <=> q LIMIT TOP_K` -> keep similarity >= MATCH_THRESHOLD -> none: `no_match` ->
group by identity (max similarity = confidence) -> distinct images over **all** faces of the identity.

## Decisions and tradeoffs
- **pgvector over FAISS/Milvus:** one datastore for relational data and vectors; ample at this scale. HNSW is approximate;
  filtered HNSW queries can return fewer rows than requested on large data (use exact scan or iterative scan at scale).
- **Identity clustering at ingest (incremental):** order-dependent and greedy, but cheap and gives instant many-to-many.
  `/cluster/rebuild` offers a global agglomerative pass for better consistency (without the same-image constraint).
- **Aggregate faces to images:** searches return face rows; users want photos. Grouping prevents duplicates and
  returns every photo of a matched person, not only the faces that hit top-K.
- **Selfie never persisted:** privacy; only its embedding is held in memory for the request.
- **Blocking model in a threadpool:** the event loop stays responsive during inference.
- **Storage interface:** `LocalStorage` today; S3/MinIO can implement the same three methods.
