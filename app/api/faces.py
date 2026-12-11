import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import build_image_url, rate_limit, require_admin, validate_event_id
from app.db.models import Face, Image
from app.db.session import get_db
from app.schemas import DeleteResponse, FaceImagesResponse, IdentityImagesResponse, ImageRef
from app.services.search import images_for_face, images_for_identity

router = APIRouter(tags=["faces"])


def _refs(images: list[Image], settings: Settings) -> list[ImageRef]:
    return [
        ImageRef(image_id=i.id, url=build_image_url(str(i.id), i.event_id, settings), path=i.path)
        for i in images
    ]


@router.get(
    "/faces/{face_id}/images",
    response_model=FaceImagesResponse,
    summary="Images for a matched face",
    description="Default scope=identity returns every image of the person this face belongs to. "
                "scope=face returns only images containing exactly this face record.",
    dependencies=[Depends(rate_limit("faces"))],
)
def face_images(
    face_id: uuid.UUID,
    scope: Literal["identity", "face"] = "identity",
    event_id: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    if event_id is not None:
        validate_event_id(event_id)
    face = db.get(Face, face_id)
    if face is None or (event_id is not None and face.event_id != event_id):
        raise HTTPException(404, "Face not found")
    ev = face.event_id
    imgs = (
        images_for_identity(db, face.identity_id, event_id=ev)
        if scope == "identity" and face.identity_id
        else images_for_face(db, face_id, event_id=ev)
    )
    page = imgs[offset : offset + limit]
    return FaceImagesResponse(
        face_id=face_id,
        identity_id=face.identity_id,
        scope=scope,
        image_count=len(page),
        total_count=len(imgs),
        images=_refs(page, settings),
    )


@router.get(
    "/identities/{identity_id}/images",
    response_model=IdentityImagesResponse,
    summary="Images for an identity",
    dependencies=[Depends(rate_limit("faces"))],
)
def identity_images(
    identity_id: uuid.UUID,
    event_id: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    if event_id is not None:
        validate_event_id(event_id)
    imgs = images_for_identity(db, identity_id, event_id=event_id)
    if not imgs:
        raise HTTPException(404, "Identity not found")
    page = imgs[offset : offset + limit]
    return IdentityImagesResponse(
        identity_id=identity_id,
        image_count=len(page),
        total_count=len(imgs),
        images=_refs(page, settings),
    )


@router.delete(
    "/faces/{face_id}",
    response_model=DeleteResponse,
    summary="Delete a face (consent / privacy)",
    description="Removes the face record and its image mappings. The image itself is kept.",
    dependencies=[Depends(require_admin), Depends(rate_limit("faces"))],
)
def delete_face(face_id: uuid.UUID, db: Session = Depends(get_db)):
    face = db.get(Face, face_id)
    if face is None:
        raise HTTPException(404, "Face not found")
    db.delete(face)
    db.commit()
    return DeleteResponse(deleted=face_id)
