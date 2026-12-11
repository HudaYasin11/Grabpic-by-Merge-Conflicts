"""Pre-download the InsightFace model so runtime needs no network."""
from app.services.face_engine import get_engine

if __name__ == "__main__":
    get_engine()
    print("buffalo_l downloaded and loadable")
