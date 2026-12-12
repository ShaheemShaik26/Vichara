from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
from ...database import get_db
from ...models.database_models.models import Document, Case, DocumentChunk, LegalEntity, Prediction, EvidencePassage
from ...services.retrieval_service import retrieve
from ...services.prediction_service import predict
from ...services.occlusion_service import hierarchical_occlusion
from ...services.explanation_service import generate_explanation
from ...services.citation_service import verify_citation

router = APIRouter(prefix="/api/v1", tags=["cases"])


class RetrieveInput(BaseModel):
    query: str = ""
    top_k: int = 10
    source_types: list[str] = []
    use_hybrid: bool = True
    use_reranker: bool = True


class PredictInput(BaseModel):
    model: str = "xlnet_bigru"
    use_retrieved_evidence: bool = False


@router.get("/cases")
def list_cases(db: Session = Depends(get_db)):
    cases = db.query(Case).order_by(Case.created_at.desc()).all()
    output = []
    for case in cases:
        prediction = db.query(Prediction).filter(Prediction.case_id == case.id).first()
        output.append({
            "id": case.id, "case_title": case.case_title, "court": case.court,
            "processing_status": case.processing_status, "created_at": case.created_at.isoformat(),
            "predicted_outcome": prediction.predicted_outcome if prediction else None,
        })
    return {"cases": output}


@router.get("/cases/{case_id}")
def get_case(case_id: str, db: Session = Depends(get_db)):
    case = db.get(Case, case_id)
    if not case:
        raise HTTPException(404, "Case not found.")
    document = db.get(Document, case.document_id) if case.document_id else None
    entities = db.query(LegalEntity).join(DocumentChunk, LegalEntity.chunk_id == DocumentChunk.id).filter(DocumentChunk.case_id == case_id).all()
    prediction = db.query(Prediction).filter(Prediction.case_id == case_id).first()
    return {
        "id": case.id, "case_title": case.case_title, "court": case.court, "case_number": case.case_number,
        "judgment_date": case.judgment_date, "input_type": case.input_type,
        "processing_status": case.processing_status, "progress": case.progress, "current_stage": case.current_stage,
        "document": {"id": document.id, "filename": document.filename, "page_count": document.page_count} if document else None,
        "entities": [{"entity_type": item.entity_type, "text": item.original_text, "normalized_value": item.normalized_value,
                      "page": item.page_number, "method": item.extraction_method} for item in entities],
        "prediction": {"id": prediction.id, "predicted_outcome": prediction.predicted_outcome,
                       "warnings": prediction.warnings_json} if prediction else None,
    }


@router.get("/cases/{case_id}/entities")
def case_entities(case_id: str, db: Session = Depends(get_db)):
    entities = db.query(LegalEntity).join(DocumentChunk, LegalEntity.chunk_id == DocumentChunk.id).filter(DocumentChunk.case_id == case_id).all()
    output = {"facts": [], "issues": [], "parties": [], "statutes": [], "precedents": [], "arguments": [], "outcome_metadata": []}
    for item in entities:
        key = {"STATUTE": "statutes", "PRECEDENT": "precedents", "CITATION": "precedents"}.get(item.entity_type)
        if key:
            output[key].append({"text": item.original_text, "normalized_value": item.normalized_value, "page": item.page_number,
                                "extraction_method": item.extraction_method, "confidence": item.confidence})
    return output


@router.post("/cases/{case_id}/retrieve")
def case_retrieve(case_id: str, payload: RetrieveInput, db: Session = Depends(get_db)):
    case = db.get(Case, case_id)
    if not case:
        raise HTTPException(404, "Case not found.")
    query = payload.query or case.case_title or "appellate legal judgment facts issues"
    return {"results": retrieve(db, case_id, query, payload.top_k, payload.source_types)}


@router.post("/cases/{case_id}/predict")
def case_predict(case_id: str, payload: PredictInput, db: Session = Depends(get_db)):
    case = db.get(Case, case_id)
    if not case:
        raise HTTPException(404, "Case not found.")
    chunks = db.query(DocumentChunk).filter(DocumentChunk.case_id == case_id).all()
    text = "\n".join(chunk.content for chunk in chunks)
    result = predict(text, payload.model)
    prediction = Prediction(case_id=case_id, model_name=result["model_name"], model_version=result["model_version"],
                            predicted_outcome=result["predicted_outcome"],
                            allowed_probability=result["probabilities"]["ALLOWED"],
                            dismissed_probability=result["probabilities"]["DISMISSED"],
                            warnings_json=result["warnings"])
    db.add(prediction)
    db.commit()
    db.refresh(prediction)
    return {"prediction_id": prediction.id, "predicted_outcome": prediction.predicted_outcome,
            "probabilities": {"ALLOWED": prediction.allowed_probability, "DISMISSED": prediction.dismissed_probability},
            "confidence": None, "calibration_method": "not_calibrated",
            "model_name": prediction.model_name, "model_version": prediction.model_version,
            "warnings": prediction.warnings_json}


@router.post("/predictions/{prediction_id}/explain")
def explain_prediction(prediction_id: str, db: Session = Depends(get_db)):
    prediction = db.get(Prediction, prediction_id)
    if not prediction:
        raise HTTPException(404, "Prediction not found.")
    case = db.get(Case, prediction.case_id)
    chunks = db.query(DocumentChunk).filter(DocumentChunk.case_id == prediction.case_id).all()
    text = "\n".join(chunk.content for chunk in chunks)
    passages = hierarchical_occlusion(text, top_k=10)
    return {"explanation_task_id": prediction_id, "status": "completed", "passages": passages}


@router.post("/predictions/{prediction_id}/generate-explanation")
def generate_prediction_explanation(prediction_id: str, db: Session = Depends(get_db)):
    prediction = db.get(Prediction, prediction_id)
    if not prediction:
        raise HTTPException(404, "Prediction not found.")
    case = db.get(Case, prediction.case_id)
    chunks = db.query(DocumentChunk).filter(DocumentChunk.case_id == prediction.case_id).all()
    facts = "\n".join(chunk.content for chunk in chunks[:3])
    structured = generate_explanation(case.case_title, facts, {
        "predicted_outcome": prediction.predicted_outcome,
    }, [])
    return {"explanation_id": prediction_id, "status": "completed", "structured": structured.model_dump()}


@router.get("/cases/{case_id}/analysis")
def case_analysis(case_id: str, db: Session = Depends(get_db)):
    case = db.get(Case, case_id)
    if not case:
        raise HTTPException(404, "Case not found.")
    chunks = db.query(DocumentChunk).filter(DocumentChunk.case_id == case_id).all()
    prediction = db.query(Prediction).filter(Prediction.case_id == case_id).first()
    evidence = retrieve(db, case_id, case.case_title or "legal judgment", top_k=10)
    passages = hierarchical_occlusion("\n".join(chunk.content for chunk in chunks), top_k=10)
    prediction_data = {
        "predicted_outcome": prediction.predicted_outcome if prediction else None,
        "probabilities": {
            "ALLOWED": prediction.allowed_probability if prediction else None,
            "DISMISSED": prediction.dismissed_probability if prediction else None,
        },
        "model_name": prediction.model_name if prediction else None,
        "model_version": prediction.model_version if prediction else None,
        "warnings": prediction.warnings_json if prediction else [
            "Prediction has not been run."
        ],
    }
    citations = [verify_citation(item["evidence_id"], {
        "source_type": item["source_type"], "citation": item["citation"], "title": item["title"]
    }) for item in evidence]
    entities = db.query(LegalEntity).join(DocumentChunk, LegalEntity.chunk_id == DocumentChunk.id).filter(DocumentChunk.case_id == case_id).all()
    structured = generate_explanation(case.case_title, "\n".join(chunk.content for chunk in chunks[:3]), prediction_data, passages)
    return {
        "case": {"id": case.id, "case_title": case.case_title, "court": case.court, "case_number": case.case_number,
                 "judgment_date": case.judgment_date, "processing_status": case.processing_status},
        "facts": [{"text": chunk.content[:500], "chunk_id": chunk.id, "page": chunk.page_start} for chunk in chunks[:5]],
        "entities": [{"type": item.entity_type, "text": item.original_text, "page": item.page_number} for item in entities],
        "prediction": prediction_data,
        "influential_passages": passages,
        "retrieved_evidence": evidence,
        "generated_explanation": structured.model_dump(),
        "citation_verifications": citations,
        "warnings": prediction_data["warnings"],
    }
