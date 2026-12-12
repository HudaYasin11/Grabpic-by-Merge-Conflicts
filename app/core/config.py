from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def normalize_database_url(url: str) -> str:
    """Ensure PostgreSQL URLs default to the installed psycopg v3 driver."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://grabpic:grabpic@localhost:5432/grabpic"
    photos_dir: str = "/data/photos"
    default_event_id: str = "default"
    match_threshold: float = 0.40    # cosine similarity needed for a selfie match
    cluster_threshold: float = 0.50  # cosine similarity to join an existing identity
    min_det_score: float = 0.50
    min_face_px: int = 40
    det_size: int = 1280
    top_k: int = 50
    max_upload_mb: int = 20
    model_name: str = "buffalo_l"

    # Security & rate limiting
    admin_api_key: str = ""
    signing_secret: str = ""
    url_ttl_sec: int = 3600
    embedding_key: str = ""
    rate_limit_per_min: int = 60
    search_rate_limit_per_min: int = 20
    image_rate_limit_per_min: int = 300

    # Clustering safety limit
    max_exact_cluster_faces: int = 5000

    # Storage backend
    storage_backend: Literal["local", "s3"] = "local"
    s3_bucket: str = ""
    s3_prefix: str = ""
    s3_endpoint_url: str = ""
    s3_region: str = "us-east-1"

    # Upload / Drive ingestion limits
    google_drive_api_key: str = ""
    max_ingest_files: int = 200

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_db_url(cls, v: str) -> str:
        return normalize_database_url(str(v))


@lru_cache
def get_settings() -> Settings:
    return Settings()
