"""Pre-download the InsightFace model so runtime needs no network."""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.services.face_engine import get_engine  # noqa: E402

if __name__ == "__main__":
    get_engine()
    print("buffalo_l downloaded and loadable")
