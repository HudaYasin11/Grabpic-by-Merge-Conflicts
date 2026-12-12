import threading
import uuid
import zipfile

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.security import rate_limit, require_admin, validate_event_id
from app.db.session import get_db
from app.schemas import ClusterResponse, DriveIngestRequest, DriveJobStatusResponse, IngestResponse
from app.services.cluster import rebuild_identities
from app.services.drive_ingest import (
    DriveImportError,
    fetch_drive_bundle,
    iter_drive_plan,
    parse_drive_url,
    plan_drive_fetch,
)
from app.services.face_engine import get_engine
from app.services.ingest import ingest_folder, ingest_items, unpack_uploaded_items
from app.storage.local import get_storage

router = APIRouter(tags=["ingest"])

_JOBS_LOCK = threading.Lock()
_DRIVE_JOBS: dict[str, DriveJobStatusResponse] = {}


def _save_job(job: DriveJobStatusResponse) -> None:
    with _JOBS_LOCK:
        _DRIVE_JOBS[job.job_id] = job
        if len(_DRIVE_JOBS) > 100:
            oldest = next(iter(_DRIVE_JOBS))
            if oldest != job.job_id:
                del _DRIVE_JOBS[oldest]


def _update_job(job_id: str, **fields) -> None:
    with _JOBS_LOCK:
        job = _DRIVE_JOBS.get(job_id)
        if job is not None:
            _DRIVE_JOBS[job_id] = job.model_copy(update=fields)


def _run_drive_job(
    job_id: str,
    url: str,
    event_id: str,
    session_factory,
    engine,
    storage,
    settings: Settings,
) -> None:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    try:
        plan = plan_drive_fetch(url, api_key=settings.google_drive_api_key, max_files=settings.max_ingest_files)
        _update_job(
            job_id,
            total_files=len(plan.entries),
            skipped_non_images=plan.skipped_non_images,
        )

        def _stream():
            for raw_item in iter_drive_plan(plan, api_key=settings.google_drive_api_key, max_file_bytes=max_bytes):
                for unpacked in unpack_uploaded_items([raw_item], max_bytes, settings.max_ingest_files):
                    yield unpacked

        def _on_progress(idx: int, rel: str, st) -> None:
            _update_job(
                job_id,
                processed_files=idx - 1,
                current_file=rel,
                new=st.new,
                skipped=st.skipped,
                skipped_non_images=plan.skipped_non_images,
                no_faces=st.no_faces,
                failed=st.failed,
                faces_detected=st.faces_detected,
            )

        with session_factory() as db:
            stats = ingest_items(
                db, engine, storage, _stream(), settings=settings, event_id=event_id, on_progress=_on_progress
            )
        _update_job(
            job_id,
            status="completed",
            processed_files=stats.new + stats.skipped + stats.failed,
            current_file="",
            new=stats.new,
            skipped=stats.skipped,
            skipped_non_images=plan.skipped_non_images,
            no_faces=stats.no_faces,
            failed=stats.failed,
            faces_detected=stats.faces_detected,
            identities=stats.identities,
            duration_sec=stats.duration_sec,
            errors=stats.errors[:20],
        )
    except (DriveImportError, ValueError, zipfile.BadZipFile) as exc:
        _update_job(job_id, status="failed", error=str(exc))
    except httpx.HTTPError as exc:
        _update_job(job_id, status="failed", error=f"Failed fetching from Google Drive: {exc}")
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc))


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest the photos folder (idempotent)",
    description="Scans PHOTOS_DIR (or event subfolder), dedupes by sha256 per event, detects faces, "
                "stores embeddings and mappings. Re-running skips already-ingested files.",
    dependencies=[Depends(require_admin), Depends(rate_limit("ingest"))],
)
async def ingest(
    event_id: str = Query("default", description="Event identifier for multi-event isolation"),
    db: Session = Depends(get_db),
    engine=Depends(get_engine),
    storage=Depends(get_storage),
    settings: Settings = Depends(get_settings),
):
    validate_event_id(event_id)
    stats = await run_in_threadpool(ingest_folder, db, engine, storage, settings, event_id)
    return IngestResponse(**stats.__dict__)


@router.post(
    "/ingest/upload",
    response_model=IngestResponse,
    summary="Upload and ingest photos, folders, or ZIP archives",
    description="Accepts multiple .jpg/.jpeg/.png files (including browser folder selection) or .zip archives, "
                "persists them to storage under `event_id`, and ingests faces.",
    dependencies=[Depends(require_admin), Depends(rate_limit("ingest"))],
)
async def ingest_upload(
    files: list[UploadFile] = File(...),
    event_id: str | None = Query(None, description="Event identifier (overrides form field)"),
    event_id_form: str = Form("default", alias="event_id"),
    db: Session = Depends(get_db),
    engine=Depends(get_engine),
    storage=Depends(get_storage),
    settings: Settings = Depends(get_settings),
):
    ev = validate_event_id(event_id if event_id is not None else event_id_form)
    raw_items: list[tuple[str, bytes]] = []
    for idx, f in enumerate(files):
        data = await f.read()
        if not data:
            continue
        raw_items.append((f.filename or f"upload_{idx}.jpg", data))
    if not raw_items:
        raise HTTPException(422, "No non-empty files uploaded")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    try:
        items = await run_in_threadpool(unpack_uploaded_items, raw_items, max_bytes, settings.max_ingest_files)
    except (ValueError, zipfile.BadZipFile) as exc:
        raise HTTPException(422, str(exc))
    if not items:
        raise HTTPException(422, "No supported .jpg, .jpeg, .png, or .zip images found in upload")

    stats = await run_in_threadpool(ingest_items, db, engine, storage, items, settings, ev)
    stats.skipped_non_images = max(0, len(raw_items) - len(items)) if not any(n.lower().endswith(".zip") for n, _ in raw_items) else 0
    return IngestResponse(**stats.__dict__)


@router.post(
    "/ingest/drive",
    response_model=IngestResponse,
    summary="Import and ingest photos from a public Google Drive link (synchronous)",
    description="Fetches .jpg/.jpeg/.png or .zip files from a public Google Drive folder or file URL "
                "('Anyone with the link'), skipping videos, sorting images, saving them under `event_id`, and ingesting faces.",
    dependencies=[Depends(require_admin), Depends(rate_limit("ingest"))],
)
async def ingest_drive(
    payload: DriveIngestRequest,
    db: Session = Depends(get_db),
    engine=Depends(get_engine),
    storage=Depends(get_storage),
    settings: Settings = Depends(get_settings),
):
    ev = validate_event_id(payload.event_id)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    try:
        bundle = await run_in_threadpool(
            fetch_drive_bundle,
            payload.url,
            settings.google_drive_api_key,
            max_bytes,
            settings.max_ingest_files,
        )
        items = await run_in_threadpool(unpack_uploaded_items, bundle.items, max_bytes, settings.max_ingest_files)
    except (DriveImportError, ValueError, zipfile.BadZipFile) as exc:
        raise HTTPException(422, str(exc))
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Failed fetching from Google Drive: {exc}")

    if not items:
        raise HTTPException(422, "No supported .jpg, .jpeg, .png, or .zip images found at Drive link")

    stats = await run_in_threadpool(ingest_items, db, engine, storage, items, settings, ev)
    stats.skipped_non_images = bundle.skipped_non_images
    return IngestResponse(**stats.__dict__)


@router.post(
    "/ingest/drive/start",
    response_model=DriveJobStatusResponse,
    status_code=202,
    summary="Start streaming background Google Drive ingestion",
    description="Validates the Drive link and starts a streaming background job that processes one image at a time.",
    dependencies=[Depends(require_admin), Depends(rate_limit("ingest"))],
)
def ingest_drive_start(
    payload: DriveIngestRequest,
    db: Session = Depends(get_db),
    engine=Depends(get_engine),
    storage=Depends(get_storage),
    settings: Settings = Depends(get_settings),
):
    ev = validate_event_id(payload.event_id)
    try:
        parse_drive_url(payload.url)
    except DriveImportError as exc:
        raise HTTPException(422, str(exc))

    job = DriveJobStatusResponse(job_id=uuid.uuid4().hex, event_id=ev, status="running")
    _save_job(job)
    session_factory = sessionmaker(bind=db.get_bind(), autoflush=False, expire_on_commit=False)
    t = threading.Thread(
        target=_run_drive_job,
        args=(job.job_id, payload.url, ev, session_factory, engine, storage, settings),
        daemon=True,
    )
    t.start()
    return job


@router.get(
    "/ingest/jobs/{job_id}",
    response_model=DriveJobStatusResponse,
    summary="Poll background Drive ingest job progress",
    dependencies=[Depends(require_admin)],
)
def ingest_job_status(job_id: str):
    with _JOBS_LOCK:
        job = _DRIVE_JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job


@router.post(
    "/cluster/rebuild",
    response_model=ClusterResponse,
    summary="Re-cluster all faces in an event into identities",
    description="Global constrained clustering within an event. Enforces same-image face separation.",
    dependencies=[Depends(require_admin), Depends(rate_limit("cluster"))],
)
async def cluster_rebuild(
    event_id: str = Query("default", description="Event identifier to re-cluster"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    validate_event_id(event_id)
    n = await run_in_threadpool(rebuild_identities, db, settings.cluster_threshold, event_id)
    return ClusterResponse(event_id=event_id, identities=n)
