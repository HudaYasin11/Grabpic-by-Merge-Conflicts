import uuid
from typing import Literal, Optional

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    new: int
    skipped: int
    no_faces: int
    failed: int
    faces_detected: int
    identities: int
    duration_sec: float
    errors: list[str] = []


class ClusterResponse(BaseModel):
    identities: int


class MatchOut(BaseModel):
    face_id: uuid.UUID
    identity_id: Optional[uuid.UUID]
    confidence: float = Field(description="Max cosine similarity in the group (0-1)")
    image_count: int
    images: list[uuid.UUID]


class SelfieSearchResponse(BaseModel):
    status: Literal["matched", "no_match", "no_face_detected", "low_quality"]
    threshold: float
    multiple_faces_in_selfie: bool = False
    message: str
    matches: list[MatchOut] = []


class ImageRef(BaseModel):
    image_id: uuid.UUID
    url: str
    path: str


class FaceImagesResponse(BaseModel):
    face_id: uuid.UUID
    identity_id: Optional[uuid.UUID]
    scope: str
    image_count: int
    images: list[ImageRef]


class IdentityImagesResponse(BaseModel):
    identity_id: uuid.UUID
    image_count: int
    images: list[ImageRef]


class FaceOut(BaseModel):
    face_id: uuid.UUID
    bbox: dict
    det_score: float
    identity_id: Optional[uuid.UUID]


class ImageDetail(BaseModel):
    image_id: uuid.UUID
    path: str
    width: Optional[int]
    height: Optional[int]
    status: str
    error: Optional[str]
    file_url: str
    faces: list[FaceOut]


class StatsResponse(BaseModel):
    images: int
    faces: int
    identities: int
    failed_images: int
    no_face_images: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    db: str


class DeleteResponse(BaseModel):
    deleted: uuid.UUID
