import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Face, Image, ImageFace
from app.db.session import get_db
from app.schemas import FaceOut, ImageDetail, StatsResponse
from app.storage.local import get_storage

router = APIRouter(tags=["images"])


@router.get("/images/{image_id}", response_model=ImageDetail, summary="Image metadata and its faces")
def image_detail(image_id: uuid.UUID, db: Session = Depends(get_db)):
    img = db.get(Image, image_id)
    if img is None:
        raise HTTPException(404, "Image not found")
    faces = db.execute(select(Face).join(ImageFace, ImageFace.face_id == Face.id)
                       .where(ImageFace.image_id == image_id)).scalars().all()
    return ImageDetail(
        image_id=img.id, path=img.path, width=img.width, height=img.height, status=img.status, error=img.error,
        file_url=f"/images/{img.id}/file",
        faces=[FaceOut(face_id=f.id, bbox=f.bbox, det_score=f.det_score, identity_id=f.identity_id) for f in faces],
    )


@router.get("/images/{image_id}/file", summary="Stream the original image file")
def image_file(image_id: uuid.UUID, db: Session = Depends(get_db), storage=Depends(get_storage)):
    img = db.get(Image, image_id)
    if img is None:
        raise HTTPException(404, "Image not found")
    try:
        return FileResponse(storage.abspath(img.path))
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Image file missing from storage")


@router.get("/stats", response_model=StatsResponse, summary="Dataset counts", tags=["system"])
def stats(db: Session = Depends(get_db)):
    count = lambda q: db.execute(q).scalar_one()
    return StatsResponse(
        images=count(select(func.count()).select_from(Image)),
        faces=count(select(func.count()).select_from(Face)),
        identities=count(select(func.count(func.distinct(Face.identity_id)))),
        failed_images=count(select(func.count()).select_from(Image).where(Image.status == "failed")),
        no_face_images=count(select(func.count()).select_from(Image).where(Image.status == "no_faces")),
    )
