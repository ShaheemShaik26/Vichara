from pathlib import Path
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session
from ...config import settings
from ...database import get_db
from ...models.database_models.models import DocumentChunk, EvidencePassage

router = APIRouter()


@router.get("/health")
def health(db: Session = Depends(get_db)):
    database = "connected"
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        database = "disconnected"
    checkpoint = Path(settings.model_dir) / "prediction" / f"{settings.prediction_model}.joblib"
    has_chunks = db.query(DocumentChunk.id).first() is not None
    has_sources = db.query(EvidencePassage.id).first() is not None
    return {
        "status": "healthy" if database == "connected" else "degraded",
        "database": database,
        "prediction_model": "loaded" if checkpoint.exists() else "not_configured",
        "retrieval_index": "uploaded_case_chunks" if has_chunks else ("source_passages" if has_sources else "not_built"),
    }
