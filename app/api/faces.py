import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Face, Image
from app.db.session import get_db
from app.schemas import DeleteResponse, FaceImagesResponse, IdentityImagesResponse, ImageRef
from app.services.search import images_for_face, images_for_identity

router = APIRouter(tags=["faces"])


def _refs(images: list[Image]) -> list[ImageRef]:
    return [ImageRef(image_id=i.id, url=f"/images/{i.id}/file", path=i.path) for i in images]


@router.get("/faces/{face_id}/images", response_model=FaceImagesResponse,
            summary="Images for a matched face",
            description="Default scope=identity returns every image of the person this face belongs to. "
                        "scope=face returns only images containing exactly this face record.")
def face_images(face_id: uuid.UUID, scope: Literal["identity", "face"] = "identity", db: Session = Depends(get_db)):
    face = db.get(Face, face_id)
    if face is None:
        raise HTTPException(404, "Face not found")
    imgs = images_for_identity(db, face.identity_id) if scope == "identity" and face.identity_id else images_for_face(db, face_id)
    return FaceImagesResponse(face_id=face_id, identity_id=face.identity_id, scope=scope,
                              image_count=len(imgs), images=_refs(imgs))


@router.get("/identities/{identity_id}/images", response_model=IdentityImagesResponse, summary="Images for an identity")
def identity_images(identity_id: uuid.UUID, db: Session = Depends(get_db)):
    imgs = images_for_identity(db, identity_id)
    if not imgs:
        raise HTTPException(404, "Identity not found")
    return IdentityImagesResponse(identity_id=identity_id, image_count=len(imgs), images=_refs(imgs))


@router.delete("/faces/{face_id}", response_model=DeleteResponse, summary="Delete a face (consent / privacy)",
               description="Removes the face record and its image mappings. The image itself is kept.")
def delete_face(face_id: uuid.UUID, db: Session = Depends(get_db)):
    face = db.get(Face, face_id)
    if face is None:
        raise HTTPException(404, "Face not found")
    db.delete(face)
    db.commit()
    return DeleteResponse(deleted=face_id)
