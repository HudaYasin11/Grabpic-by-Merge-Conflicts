import hmac
import io
import mimetypes
import tempfile
import threading
import uuid
import zipfile
from pathlib import Path

from PIL import Image as PILImage, ImageOps

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import (
    _extract_api_key,
    build_image_url,
    rate_limit,
    validate_event_id,
    verify_image_token,
)
from app.db.models import Face, Image, ImageFace
from app.db.session import get_db
from app.schemas import EventsResponse, FaceOut, ImageDetail, ImageExportRequest, StatsResponse
from app.storage.local import get_storage

router = APIRouter(tags=["images"])
_THUMB_SEM = threading.Semaphore(2)
_THUMB_DIR = Path(tempfile.gettempdir()) / "grabpic_thumbs"


def _get_or_make_thumb(image_id: uuid.UUID, src_path: str | None, src_bytes: bytes | None) -> Path:
    _THUMB_DIR.mkdir(parents=True, exist_ok=True)
    out = _THUMB_DIR / f"{image_id}.jpg"
    if out.is_file():
        return out
    with _THUMB_SEM:
        if out.is_file():
            return out
        with (PILImage.open(src_path) if src_path else PILImage.open(io.BytesIO(src_bytes or b""))) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((480, 480), PILImage.Resampling.BILINEAR)
            tmp = out.with_suffix(".tmp")
            im.save(tmp, format="JPEG", quality=82, optimize=True)
            tmp.replace(out)
    return out


def _has_admin_key(request: Request, settings: Settings) -> bool:
    if not settings.admin_api_key:
        return False
    provided = _extract_api_key(request)
    return bool(provided and hmac.compare_digest(provided, settings.admin_api_key))


def _authorize_image_access(
    request: Request,
    img: Image,
    token: str | None,
    settings: Settings,
) -> None:
    if not settings.signing_secret:
        return
    if _has_admin_key(request, settings):
        return
    if token and verify_image_token(token, str(img.id), img.event_id, settings.signing_secret):
        return
    raise HTTPException(403, "Missing or invalid image access token")


@router.get(
    "/images/{image_id}",
    response_model=ImageDetail,
    summary="Image metadata and its faces",
    dependencies=[Depends(rate_limit("images"))],
)
def image_detail(
    image_id: uuid.UUID,
    event_id: str | None = Query(None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    if event_id is not None:
        validate_event_id(event_id)
    img = db.get(Image, image_id)
    if img is None or (event_id is not None and img.event_id != event_id):
        raise HTTPException(404, "Image not found")
    faces = db.execute(
        select(Face).join(ImageFace, ImageFace.face_id == Face.id).where(ImageFace.image_id == image_id)
    ).scalars().all()
    return ImageDetail(
        image_id=img.id,
        event_id=img.event_id,
        path=img.path,
        width=img.width,
        height=img.height,
        status=img.status,
        error=img.error,
        file_url=build_image_url(str(img.id), img.event_id, settings),
        faces=[FaceOut(face_id=f.id, bbox=f.bbox, det_score=f.det_score, identity_id=f.identity_id) for f in faces],
    )


@router.get(
    "/images/{image_id}/file",
    summary="Stream the original image file",
    dependencies=[Depends(rate_limit("image_files", "image_rate_limit_per_min"))],
)
def image_file(
    request: Request,
    image_id: uuid.UUID,
    token: str | None = Query(None),
    event_id: str | None = Query(None),
    thumb: bool = Query(False),
    db: Session = Depends(get_db),
    storage=Depends(get_storage),
    settings: Settings = Depends(get_settings),
):
    if event_id is not None:
        validate_event_id(event_id)
    img = db.get(Image, image_id)
    if img is None or (event_id is not None and img.event_id != event_id):
        raise HTTPException(404, "Image not found")
    _authorize_image_access(request, img, token, settings)
    try:
        local_path = storage.abspath(img.path, img.event_id)
        if local_path is not None:
            if not Path(local_path).is_file():
                raise HTTPException(404, "Image file missing from storage")
            if thumb:
                thumb_path = _get_or_make_thumb(img.id, local_path, None)
                return FileResponse(thumb_path, media_type="image/jpeg")
            return FileResponse(local_path)
        data = storage.read(img.path, img.event_id)
        if thumb:
            thumb_path = _get_or_make_thumb(img.id, None, data)
            return FileResponse(thumb_path, media_type="image/jpeg")
        media_type, _ = mimetypes.guess_type(img.path)
        return Response(content=data, media_type=media_type or "application/octet-stream")
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Image file missing from storage")


@router.post(
    "/images/export",
    summary="Download matched images as a ZIP archive",
    dependencies=[Depends(rate_limit("export"))],
)
def export_images_zip(
    request: Request,
    payload: ImageExportRequest,
    db: Session = Depends(get_db),
    storage=Depends(get_storage),
    settings: Settings = Depends(get_settings),
):
    ev = validate_event_id(payload.event_id)
    unique_ids = list(dict.fromkeys(payload.image_ids))
    imgs = db.execute(
        select(Image).where(Image.id.in_(unique_ids), Image.event_id == ev)
    ).scalars().all()
    by_id = {i.id: i for i in imgs}
    if not by_id:
        raise HTTPException(404, "No matching images found")

    buf = io.BytesIO()
    seen_names: set[str] = set()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for iid in unique_ids:
            img = by_id.get(iid)
            if img is None:
                continue
            _authorize_image_access(request, img, payload.tokens.get(str(iid)), settings)
            try:
                data = storage.read(img.path, img.event_id)
            except (ValueError, FileNotFoundError):
                continue
            name = Path(img.path).name
            if name in seen_names:
                stem = Path(name).stem
                suffix = Path(name).suffix
                name = f"{stem}_{str(iid)[:8]}{suffix}"
            seen_names.add(name)
            zf.writestr(name, data)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="grabpic-{ev}.zip"'},
    )


@router.get(
    "/stats",
    response_model=StatsResponse,
    summary="Dataset counts",
    tags=["system"],
    dependencies=[Depends(rate_limit("stats"))],
)
def stats(event_id: str | None = Query(None), db: Session = Depends(get_db)):
    if event_id is not None:
        validate_event_id(event_id)
    img_filter = (Image.event_id == event_id) if event_id is not None else True
    face_filter = (Face.event_id == event_id) if event_id is not None else True
    count = lambda q: db.execute(q).scalar_one()
    return StatsResponse(
        event_id=event_id,
        images=count(select(func.count()).select_from(Image).where(img_filter)),
        faces=count(select(func.count()).select_from(Face).where(face_filter)),
        identities=count(select(func.count(func.distinct(Face.identity_id))).where(face_filter)),
        failed_images=count(select(func.count()).select_from(Image).where(img_filter, Image.status == "failed")),
        no_face_images=count(select(func.count()).select_from(Image).where(img_filter, Image.status == "no_faces")),
    )


@router.get(
    "/events",
    response_model=EventsResponse,
    summary="List known event IDs",
    tags=["system"],
    dependencies=[Depends(rate_limit("stats"))],
)
def list_events(db: Session = Depends(get_db)):
    rows = db.execute(select(func.distinct(Image.event_id)).order_by(Image.event_id)).scalars().all()
    return EventsResponse(events=list(rows))
