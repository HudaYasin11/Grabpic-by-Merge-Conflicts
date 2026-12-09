from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.schemas import ClusterResponse, IngestResponse
from app.services.cluster import rebuild_identities
from app.services.face_engine import get_engine
from app.services.ingest import ingest_folder
from app.storage.local import get_storage

router = APIRouter(tags=["ingest"])


@router.post("/ingest", response_model=IngestResponse, summary="Ingest the photos folder (idempotent)",
             description="Scans PHOTOS_DIR, dedupes by sha256, detects faces, stores embeddings and mappings. "
                         "Re-running skips already-ingested files. Corrupt files are recorded as `failed`.")
async def ingest(db: Session = Depends(get_db), engine=Depends(get_engine), storage=Depends(get_storage),
                 settings: Settings = Depends(get_settings)):
    stats = await run_in_threadpool(ingest_folder, db, engine, storage, settings)
    return IngestResponse(**stats.__dict__)


@router.post("/cluster/rebuild", response_model=ClusterResponse, summary="Re-cluster all faces into identities",
             description="Global agglomerative clustering. Replaces identity ids. Does not forbid same-image merges.")
async def cluster_rebuild(db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    n = await run_in_threadpool(rebuild_identities, db, settings.cluster_threshold)
    return ClusterResponse(identities=n)
