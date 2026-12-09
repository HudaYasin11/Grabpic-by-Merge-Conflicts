import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api import faces, health, images, ingest, search

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("grabpic")
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.services.face_engine import get_engine
    try:
        get_engine()  # load model once at startup
    except Exception:
        log.exception("Face model failed to load; /health will report degraded")
    yield


app = FastAPI(
    title="GrabPic",
    version="1.0.0",
    description="Selfie-based event photo retrieval. Probabilistic face matching on a consented sample set; "
                "see docs/LIMITATIONS.md.",
    lifespan=lifespan,
)
for r in (health.router, ingest.router, search.router, faces.router, images.router):
    app.include_router(r)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")
