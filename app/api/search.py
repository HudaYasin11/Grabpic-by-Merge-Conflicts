from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import build_image_url, protect_embedding, rate_limit, validate_event_id
from app.db.session import get_db
from app.schemas import MatchOut, SelfieSearchResponse
from app.services.face_engine import InvalidImageError, get_engine
from app.services.search import find_matches

router = APIRouter(tags=["search"])


@router.post(
    "/search/selfie",
    response_model=SelfieSearchResponse,
    summary="Find photos by selfie",
    description="Upload a selfie (multipart field `selfie`). Processed in memory only; never stored. "
                "Status is one of matched | no_match | no_face_detected | low_quality.",
    dependencies=[Depends(rate_limit("search", "search_rate_limit_per_min"))],
)
async def search_selfie(
    selfie: UploadFile = File(...),
    event_id: str | None = Query(None, description="Event identifier (overrides form field)"),
    event_id_form: str = Form("default", alias="event_id"),
    db: Session = Depends(get_db),
    engine=Depends(get_engine),
    settings: Settings = Depends(get_settings),
):
    ev = validate_event_id(event_id if event_id is not None else event_id_form)
    thr = settings.match_threshold
    data = await selfie.read()
    if not data:
        raise HTTPException(422, "Empty upload")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
    try:
        result = await run_in_threadpool(engine.analyze, data)
    except InvalidImageError as exc:
        raise HTTPException(422, str(exc))

    if not result.faces:
        return SelfieSearchResponse(
            event_id=ev, status="no_face_detected", threshold=thr,
            message="No face found. Use a clear, front-facing selfie.",
        )
    multi = len(result.faces) > 1
    face = max(result.faces, key=lambda f: f.face_px)
    if face.det_score < settings.min_det_score or face.face_px < settings.min_face_px:
        return SelfieSearchResponse(
            event_id=ev, status="low_quality", threshold=thr, multiple_faces_in_selfie=multi,
            message="Face is too small or unclear. Move closer and use better light.",
        )

    query_emb = protect_embedding(face.embedding, settings.embedding_key)
    matches = await run_in_threadpool(find_matches, db, query_emb, thr, settings.top_k, ev)
    note = " Several faces were found; the largest was used." if multi else ""
    if not matches:
        return SelfieSearchResponse(
            event_id=ev, status="no_match", threshold=thr, multiple_faces_in_selfie=multi,
            message="No photos found for this face." + note,
        )
    return SelfieSearchResponse(
        event_id=ev,
        status="matched",
        threshold=thr,
        multiple_faces_in_selfie=multi,
        message=f"{len(matches)} likely match(es). Matching is probabilistic." + note,
        matches=[
            MatchOut(
                face_id=m.face_id,
                identity_id=m.identity_id,
                confidence=m.confidence,
                image_count=len(m.image_ids),
                images=m.image_ids,
                image_urls=[build_image_url(str(iid), ev, settings) for iid in m.image_ids],
            )
            for m in matches
        ],
    )
