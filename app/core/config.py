from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://grabpic:grabpic@localhost:5432/grabpic"
    photos_dir: str = "/data/photos"
    match_threshold: float = 0.40    # cosine similarity needed for a selfie match
    cluster_threshold: float = 0.50  # cosine similarity to join an existing identity
    min_det_score: float = 0.50
    min_face_px: int = 40
    det_size: int = 1280
    top_k: int = 50
    max_upload_mb: int = 10
    model_name: str = "buffalo_l"


@lru_cache
def get_settings() -> Settings:
    return Settings()
