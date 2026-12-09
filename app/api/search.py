from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.schemas import MatchOut, SelfieSearchResponse
from app.services.face_engine import InvalidImageError, get_engine
from app.services.search import find_matches

router = APIRouter(tags=["search"])


@router.post("/search/selfie", response_model=SelfieSearchResponse, summary="Find photos by selfie",
             description="Upload a selfie (multipart field `selfie`). Processed in memory only; never stored. "
                         "Status is one of matched | no_match | no_face_detected | low_quality.")
async def search_selfie(selfie: UploadFile = File(...), db: Session = Depends(get_db),
                        engine=Depends(get_engine), settings: Settings = Depends(get_settings)):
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
        return SelfieSearchResponse(status="no_face_detected", threshold=thr,
                                    message="No face found. Use a clear, front-facing selfie.")
    multi = len(result.faces) > 1
    face = max(result.faces, key=lambda f: f.face_px)
    if face.det_score < settings.min_det_score or face.face_px < settings.min_face_px:
        return SelfieSearchResponse(status="low_quality", threshold=thr, multiple_faces_in_selfie=multi,
                                    message="Face is too small or unclear. Move closer and use better light.")

    matches = await run_in_threadpool(find_matches, db, face.embedding, thr, settings.top_k)
    note = " Several faces were found; the largest was used." if multi else ""
    if not matches:
        return SelfieSearchResponse(status="no_match", threshold=thr, multiple_faces_in_selfie=multi,
                                    message="No photos found for this face." + note)
    return SelfieSearchResponse(
        status="matched", threshold=thr, multiple_faces_in_selfie=multi,
        message=f"{len(matches)} likely match(es). Matching is probabilistic." + note,
        matches=[MatchOut(face_id=m.face_id, identity_id=m.identity_id, confidence=m.confidence,
                          image_count=len(m.image_ids), images=m.image_ids) for m in matches],
    )
