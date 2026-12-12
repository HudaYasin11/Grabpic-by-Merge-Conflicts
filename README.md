# GrabPic: selfie-based event photo retrieval

Ingest a folder (or S3 prefix) of event photos, detect every face, store embeddings in PostgreSQL + pgvector, and let a
user upload a selfie to get back the photos they likely appear in. Prototype for a **consented** dataset.
Face matching is probabilistic; see [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

**Stack:** Python 3.11, FastAPI, InsightFace `buffalo_l` (SCRFD + ArcFace 512-d, ONNX CPU), PostgreSQL + pgvector (HNSW, cosine),
SQLAlchemy 2 + Alembic, pytest.

## 60-second quickstart
Requires Python 3.11 and a PostgreSQL database with the `pgvector` extension enabled (e.g. Supabase or local PostgreSQL).

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                  # configure DATABASE_URL (postgresql+psycopg://...), secrets, PHOTOS_DIR
# put consented .jpg/.png photos in sample_data/photos/ (or sample_data/photos/<event_id>/ for named events)
alembic upgrade head                  # apply database schema
uvicorn app.main:app --host 0.0.0.0 --port 8000
curl -X POST -H "X-API-Key: $ADMIN_API_KEY" "http://localhost:8000/ingest?event_id=default"
open http://localhost:8000            # selfie UI; Swagger at /docs
```

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| POST | `/ingest` | Scan event folder/prefix, dedupe by sha256 per event, detect faces, assign identities (`X-API-Key` if `ADMIN_API_KEY` set) |
| POST | `/ingest/upload` | Upload local photos, folders, or `.zip` archives from browser/API and ingest into `event_id` (`X-API-Key` if `ADMIN_API_KEY` set) |
| POST | `/ingest/drive` | Import & ingest photos/ZIPs from a public Google Drive folder or file link (`X-API-Key` if `ADMIN_API_KEY` set) |
| POST | `/cluster/rebuild` | Global constrained re-clustering within an `event_id` (`X-API-Key` if `ADMIN_API_KEY` set) |
| POST | `/search/selfie` | Multipart `selfie` (+ optional `event_id`) -> `matched / no_match / no_face_detected / low_quality` |
| GET | `/faces/{face_id}/images` | Paginated images for a face's identity (`?scope=face`, `?limit=`, `?offset=`) |
| GET | `/identities/{id}/images` | Paginated images for an identity |
| GET | `/images/{id}` | Metadata + faces (bbox, score, identity) |
| GET | `/images/{id}/file` | Stream the image (requires `?token=` when `SIGNING_SECRET` is set) |
| POST | `/images/export` | Download matched photos as a ZIP archive |
| DELETE | `/faces/{face_id}` | Remove a face record for consent/privacy (`X-API-Key` if `ADMIN_API_KEY` set) |
| GET | `/events`, `/stats`, `/health` | Event IDs, counts (optional `?event_id=`), DB + model liveness |

Import `docs/grabpic.postman_collection.json` into Postman (variable `{{baseUrl}}`).

## Config (env vars)
| Var | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg://...` | PostgreSQL URL (`postgresql://` is normalized to `+psycopg`) |
| `PHOTOS_DIR` | `/data/photos` | Local ingest folder (`PHOTOS_DIR/<event_id>` for non-default events) |
| `DEFAULT_EVENT_ID` | `default` | Default event identifier |
| `MATCH_THRESHOLD` | `0.40` | Min cosine similarity for a selfie match |
| `CLUSTER_THRESHOLD` | `0.50` | Min similarity to join an existing identity |
| `MIN_DET_SCORE` / `MIN_FACE_PX` | `0.50` / `40` | Detection quality gates (enforced at both ingest and search) |
| `DET_SIZE` | `1280` | Detector input size |
| `TOP_K` | `50` | ANN candidates per search |
| `MAX_UPLOAD_MB` | `20` | Per-image size limit in MB (413 above) |
| `ADMIN_API_KEY` | `""` | Protects `/ingest`, `/cluster/rebuild`, `DELETE /faces/{id}` |
| `SIGNING_SECRET` | `""` | Enables HMAC-signed image URLs (`?token=...`, TTL `URL_TTL_SEC`) |
| `EMBEDDING_KEY` | `""` | Protects stored embeddings (keyed orthogonal transform + `embedding_enc`) |
| `RATE_LIMIT_PER_MIN` / `SEARCH_RATE_LIMIT_PER_MIN` | `60` / `20` | Per-IP sliding-window limits (`0` disables) |
| `STORAGE_BACKEND` | `local` | `local` or `s3` (`S3_BUCKET`, `S3_PREFIX`, `S3_ENDPOINT_URL`, `S3_REGION`) |
| `GOOGLE_DRIVE_API_KEY` | `""` | Optional Google Drive API v3 key (public Drive folder/file links also work without a key) |
| `MAX_INGEST_FILES` | `200` | Max images per upload / Google Drive import batch |

Calibrate thresholds with `make evaluate` (needs `sample_data/ground_truth.csv`, or run `python -m scripts.evaluate --synthetic` for a synthetic baseline).

## Deploy on Railway
The repo includes [Dockerfile](Dockerfile), [.dockerignore](.dockerignore), and [railway.toml](railway.toml) so Railway installs C++/OpenCV system deps, bakes the `buffalo_l` model into the image, runs `alembic upgrade head`, and starts `uvicorn` on `$PORT`:
1. Push to GitHub and create a Railway service from the repo.
2. Set `DATABASE_URL` (`postgresql+psycopg://...`), `ADMIN_API_KEY`, `SIGNING_SECRET`, `EMBEDDING_KEY`, and `MAX_UPLOAD_MB=20` in Railway Variables.
3. Attach a Railway Volume at `/data/photos` (`PHOTOS_DIR=/data/photos`) **or** set `STORAGE_BACKEND=s3` (with `S3_BUCKET`, `S3_ENDPOINT_URL`, `S3_REGION`, and `boto3`).

## Tests
With a PostgreSQL + `pgvector` database available: `TEST_DATABASE_URL=... pytest -q` (or `make test`).
Tests use a deterministic fake face engine (`tests/fake_engine.py`) and cover ingestion, quality gates, constrained clustering,
multi-event isolation, auth, signed URLs, rate limiting, embedding encryption, S3 storage, and ZIP export.
