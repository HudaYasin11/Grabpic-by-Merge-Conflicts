import uuid
from typing import Literal, Optional

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    event_id: str = "default"
    new: int
    skipped: int
    skipped_non_images: int = 0
    no_faces: int
    failed: int
    faces_detected: int
    identities: int
    duration_sec: float
    errors: list[str] = []


class ClusterResponse(BaseModel):
    event_id: str = "default"
    identities: int


class DriveIngestRequest(BaseModel):
    url: str = Field(..., min_length=10, description="Public Google Drive folder, image, or ZIP link")
    event_id: str = "default"


class DriveJobStatusResponse(BaseModel):
    job_id: str
    event_id: str
    status: Literal["running", "completed", "failed"]
    total_files: int = 0
    processed_files: int = 0
    current_file: str = ""
    new: int = 0
    skipped: int = 0
    skipped_non_images: int = 0
    no_faces: int = 0
    failed: int = 0
    faces_detected: int = 0
    identities: int = 0
    duration_sec: float = 0.0
    errors: list[str] = []
    error: Optional[str] = None


class MatchOut(BaseModel):
    face_id: uuid.UUID
    identity_id: Optional[uuid.UUID]
    confidence: float = Field(description="Max cosine similarity in the group (0-1)")
    image_count: int
    images: list[uuid.UUID]
    image_urls: list[str] = []


class SelfieSearchResponse(BaseModel):
    event_id: str = "default"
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
    total_count: int = 0
    images: list[ImageRef]


class IdentityImagesResponse(BaseModel):
    identity_id: uuid.UUID
    image_count: int
    total_count: int = 0
    images: list[ImageRef]


class FaceOut(BaseModel):
    face_id: uuid.UUID
    bbox: dict
    det_score: float
    identity_id: Optional[uuid.UUID]


class ImageDetail(BaseModel):
    image_id: uuid.UUID
    event_id: str = "default"
    path: str
    width: Optional[int]
    height: Optional[int]
    status: str
    error: Optional[str]
    file_url: str
    faces: list[FaceOut]


class ImageExportRequest(BaseModel):
    event_id: str = "default"
    image_ids: list[uuid.UUID] = Field(..., min_length=1, max_length=100)
    tokens: dict[str, str] = Field(default_factory=dict)


class StatsResponse(BaseModel):
    event_id: Optional[str] = None
    images: int
    faces: int
    identities: int
    failed_images: int
    no_face_images: int


class EventsResponse(BaseModel):
    events: list[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    db: str


class DeleteResponse(BaseModel):
    deleted: uuid.UUID
