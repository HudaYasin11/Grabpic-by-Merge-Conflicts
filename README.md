# GrabPic: selfie-based event photo retrieval

Ingest a folder of event photos, detect every face, store embeddings in PostgreSQL + pgvector, and let a
user upload a selfie to get back the photos they likely appear in. Hackathon prototype for a **consented**
sample dataset. Face matching is probabilistic; see [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

**Stack:** Python 3.11, FastAPI, InsightFace `buffalo_l` (SCRFD + ArcFace 512-d, ONNX CPU), PostgreSQL + pgvector (HNSW, cosine),
SQLAlchemy 2 + Alembic, pytest.

## 60-second quickstart
Requires Python 3.11 and a PostgreSQL database with the `pgvector` extension enabled (e.g. Supabase or local PostgreSQL).

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                  # configure DATABASE_URL and PHOTOS_DIR
# put consented .jpg/.png photos in sample_data/photos/
alembic upgrade head                  # apply database schema
uvicorn app.main:app --host 0.0.0.0 --port 8000
curl -X POST http://localhost:8000/ingest
open http://localhost:8000            # selfie UI; Swagger at /docs
```

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| POST | `/ingest` | Scan photos dir, dedupe by sha256, detect faces, assign identities. Idempotent |
| POST | `/cluster/rebuild` | Global re-clustering of all faces into identities |
| POST | `/search/selfie` | Multipart `selfie` -> `matched / no_match / no_face_detected / low_quality` |
| GET | `/faces/{face_id}/images` | Images for a face's identity (`?scope=face` for that face only) |
| GET | `/identities/{id}/images` | Images for an identity |
| GET | `/images/{id}` | Metadata + faces (bbox, score, identity) |
| GET | `/images/{id}/file` | Stream the image |
| DELETE | `/faces/{face_id}` | Remove a face record (consent/privacy) |
| GET | `/stats`, `/health` | Counts; DB + model liveness |

Import `docs/grabpic.postman_collection.json` into Postman (variable `{{baseUrl}}`).

## 3-minute demo script
1. `POST /ingest` -> show counts. Run it again -> everything `skipped` (idempotent).
2. Upload a **known** person's selfie at `/` -> `matched`, photo grid with confidence.
3. Upload a **stranger's** selfie (or a landscape) -> `no_match` / `no_face_detected`.
4. Take `face_id` from step 2 -> `GET /faces/{id}/images`.
5. Prove many-to-many in SQL (via `psql "$DATABASE_URL"` or your Postgres client):
```sql
-- one identity -> many images
SELECT f.identity_id, count(DISTINCT imf.image_id) AS images
FROM faces f JOIN image_faces imf ON imf.face_id = f.id GROUP BY 1 ORDER BY 2 DESC LIMIT 5;
-- one image -> many identities
SELECT imf.image_id, count(DISTINCT f.identity_id) AS people
FROM faces f JOIN image_faces imf ON imf.face_id = f.id GROUP BY 1 ORDER BY 2 DESC LIMIT 5;
```
6. Restart `uvicorn` -> data persists in PostgreSQL.

## Config (env vars)
| Var | Default | Meaning |
|---|---|---|
| `MATCH_THRESHOLD` | 0.40 | Min cosine similarity for a selfie match |
| `CLUSTER_THRESHOLD` | 0.50 | Min similarity to join an existing identity at ingest |
| `MIN_DET_SCORE` / `MIN_FACE_PX` | 0.50 / 40 | Detection quality gates |
| `DET_SIZE` | 1280 | Detector input size (small faces in wide shots) |
| `TOP_K` | 50 | ANN candidates per search |
| `MAX_UPLOAD_MB` | 10 | Selfie size limit (413 above) |
| `PHOTOS_DIR` | /data/photos | Ingest folder |

Thresholds are starting points. Calibrate with `make evaluate` (needs `sample_data/ground_truth.csv`, see `sample_data/README.md`).

## Tests
With a PostgreSQL + `pgvector` database available: `TEST_DATABASE_URL=... pytest -q` (or `make test`).
Tests use a deterministic fake face engine, so the model is not needed. 25 tests cover idempotency, corrupt files,
multi-face images, many-to-many, thresholds and boundaries, aggregation, selfie edge cases, 404/413/422, delete.

## Layout
`app/api` routes, `app/services` (face_engine, ingest, search, cluster), `app/db` models, `alembic/` migration,
`scripts/` (model download, evaluation), `tests/`, `docs/` (architecture, limitations, Postman).
