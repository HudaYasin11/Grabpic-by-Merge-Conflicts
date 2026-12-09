from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas import HealthResponse
from app.services.face_engine import get_engine

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Liveness: checks DB and model")
def health(db: Session = Depends(get_db), engine=Depends(get_engine)):
    try:
        db.execute(text("SELECT 1"))
        db_status = "ok"
    except Exception:
        db_status = "error"
    loaded = bool(getattr(engine, "loaded", False))
    return HealthResponse(status="ok" if db_status == "ok" and loaded else "degraded", model_loaded=loaded, db=db_status)
