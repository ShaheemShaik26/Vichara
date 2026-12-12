from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app
from app.database import SessionLocal
from app.models.database_models.models import Case, Document, DocumentChunk, LegalEntity, Prediction

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["database"] == "connected"


def test_research_metrics_endpoint_removed():
    response = client.get("/api/v1/evaluation/summary")
    assert response.status_code == 404


def test_text_upload_and_analysis():
    upload = client.post("/api/v1/documents/text", json={
        "case_title": "Test Appeal",
        "court": "Supreme Court of India",
        "text": "The appellant argued under Article 21. The court considered the facts and dismissed the appeal.",
    })
    assert upload.status_code == 200
    case_id = upload.json()["case_id"]
    document_id = upload.json()["document_id"]
    try:
        process = client.post(f"/api/v1/documents/{document_id}/process")
        assert process.status_code == 200
        analysis = client.get(f"/api/v1/cases/{case_id}/analysis")
        assert analysis.status_code == 200
        assert analysis.json()["prediction"]["predicted_outcome"] is None
    finally:
        db = SessionLocal()
        try:
            case = db.get(Case, case_id)
            document = db.get(Document, document_id)
            chunk_ids = [row[0] for row in db.query(DocumentChunk.id).filter(DocumentChunk.case_id == case_id).all()]
            if chunk_ids:
                db.query(LegalEntity).filter(LegalEntity.chunk_id.in_(chunk_ids)).delete(synchronize_session=False)
            db.query(Prediction).filter(Prediction.case_id == case_id).delete(synchronize_session=False)
            db.query(DocumentChunk).filter(DocumentChunk.case_id == case_id).delete(synchronize_session=False)
            if case:
                db.delete(case)
            paths = [document.storage_path, document.extracted_text_path] if document else []
            if document:
                db.delete(document)
            db.commit()
            for path in paths:
                if path and Path(path).exists():
                    Path(path).unlink()
        finally:
            db.close()
