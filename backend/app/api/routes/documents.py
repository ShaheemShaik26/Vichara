import shutil
import uuid
from pathlib import Path
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from ...database import get_db
from ...config import settings
from ...models.database_models.models import Document, Case, DocumentChunk, LegalEntity
from ...services.document_service import extract_pdf, normalize_text, segment_text, sha256
from ...services.extraction_service import extract_entities

router = APIRouter(prefix="/api/v1", tags=["documents"])


class TextInput(BaseModel):
    case_title: str = ""
    court: str = ""
    case_number: str = ""
    judgment_date: str | None = None
    text: str


def create_document(db: Session, *, filename: str, mime_type: str, storage_path: str,
                    file_size: int, checksum: str, text: str, case_title: str,
                    court: str = "", case_number: str = "", judgment_date: str | None = None,
                    input_type: str = "text"):
    document = Document(filename=filename, storage_path=storage_path, mime_type=mime_type,
                        file_size=file_size, checksum_sha256=checksum, extraction_status="extracted",
                        page_count=max(1, text.count("[PAGE ")))
    db.add(document)
    db.flush()
    case = Case(document_id=document.id, case_title=case_title or "Untitled case", court=court,
                case_number=case_number, judgment_date=judgment_date, input_type=input_type,
                processing_status="uploaded", progress=10, current_stage="document_extraction")
    db.add(case)
    db.commit()
    db.refresh(case)
    extracted_path = Path(settings.extracted_dir) / f"{document.id}.txt"
    extracted_path.write_text(normalize_text(text), encoding="utf-8")
    document.extracted_text_path = str(extracted_path)
    db.commit()
    return document, case


@router.post("/documents/upload")
async def upload_document(db: Session = Depends(get_db),
                          file: UploadFile = File(...),
                          case_title: str = Form(""),
                          court: str = Form(""),
                          case_number: str = Form(""),
                          judgment_date: str | None = Form(None)):
    if not file.filename:
        raise HTTPException(400, "A filename is required.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise HTTPException(400, "Only PDF and TXT documents are supported.")
    if file.size and file.size > settings.max_upload_size_mb * 1024 * 1024:
        raise HTTPException(413, "File exceeds the configured upload size limit.")
    document_id = str(uuid.uuid4())
    destination = Path(settings.upload_dir) / f"{document_id}{suffix}"
    with destination.open("wb") as handle:
        shutil.copyfileobj(file.file, handle)
    checksum = sha256(destination)
    text = ""
    warnings = []
    if suffix == ".pdf":
        text, pages, warnings = extract_pdf(destination)
    else:
        text = destination.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        raise HTTPException(422, "No text could be extracted from the document.")
    document, case = create_document(db, filename=file.filename, mime_type=file.content_type or "application/octet-stream",
                                     storage_path=str(destination), file_size=destination.stat().st_size,
                                     checksum=checksum, text=text, case_title=case_title, court=court,
                                     case_number=case_number, judgment_date=judgment_date, input_type="pdf" if suffix == ".pdf" else "text")
    if warnings:
        case.errors_json = warnings
        db.commit()
    return {"document_id": document.id, "case_id": case.id, "status": "uploaded"}


@router.post("/documents/text")
def text_document(payload: TextInput, db: Session = Depends(get_db)):
    if not payload.text.strip():
        raise HTTPException(422, "Text input is required.")
    document_id = str(uuid.uuid4())
    destination = Path(settings.upload_dir) / f"{document_id}.txt"
    destination.write_text(payload.text, encoding="utf-8")
    document, case = create_document(db, filename="pasted-case.txt", mime_type="text/plain",
                                     storage_path=str(destination), file_size=destination.stat().st_size,
                                     checksum=sha256(destination), text=payload.text, case_title=payload.case_title,
                                     court=payload.court, case_number=payload.case_number,
                                     judgment_date=payload.judgment_date, input_type="text")
    return {"document_id": document.id, "case_id": case.id, "status": "created"}


@router.post("/documents/{document_id}/process")
def process_document(document_id: str, db: Session = Depends(get_db)):
    document = db.get(Document, document_id)
    if not document:
        raise HTTPException(404, "Document not found.")
    case = db.query(Case).filter(Case.document_id == document_id).first()
    text_path = Path(document.extracted_text_path) if document.extracted_text_path else None
    text = text_path.read_text(encoding="utf-8") if text_path and text_path.exists() else ""
    if not text:
        text = normalize_text(Path(document.storage_path).read_text(encoding="utf-8", errors="replace"))
    chunks = segment_text(document.id, text)
    db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).delete()
    db.commit()
    created_chunks = []
    for chunk in chunks:
        row = DocumentChunk(case_id=case.id, **chunk)
        db.add(row)
        db.flush()
        chunk["id"] = row.id
        created_chunks.append(chunk)
    for entity in extract_entities(db, document.id, created_chunks):
        db.add(LegalEntity(chunk_id=entity["chunk_id"], **{k: v for k, v in entity.items() if k != "chunk_id"}))
    case.processing_status = "completed"
    case.progress = 100
    case.current_stage = "completed"
    document.extraction_status = "completed"
    db.commit()
    return {"document_id": document_id, "status": "completed", "task_id": document_id, "chunk_count": len(created_chunks)}


@router.get("/documents/{document_id}/status")
def document_status(document_id: str, db: Session = Depends(get_db)):
    document = db.get(Document, document_id)
    if not document:
        raise HTTPException(404, "Document not found.")
    case = db.query(Case).filter(Case.document_id == document_id).first()
    return {"document_id": document_id, "status": case.processing_status, "progress": case.progress,
            "current_stage": case.current_stage, "errors": case.errors_json}
