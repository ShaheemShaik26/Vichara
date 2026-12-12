from fastapi import APIRouter
from pathlib import Path

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])


@router.post("/knowledge-base/ingest")
def ingest():
    return {"status": "blocked", "detail": "No licensed corpus supplied. Use a documented ingestion script."}


@router.post("/knowledge-base/rebuild-index")
def rebuild():
    return {"status": "blocked", "detail": "No genuine legal source corpus is available."}


@router.get("/knowledge-base/status")
def kb_status():
    return {"source_count": 0, "index_status": "not_built", "limitation": "No authorized legal corpus supplied."}
