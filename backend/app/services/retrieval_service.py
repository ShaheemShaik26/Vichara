import re
from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session
from ..models.database_models.models import EvidencePassage, DocumentChunk


def tokenize(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())


def retrieve(db: Session, case_id: str, query: str, top_k: int = 10, source_types=None):
    evidence = db.query(EvidencePassage).all()
    if not evidence:
        chunks = db.query(DocumentChunk).filter(DocumentChunk.case_id == case_id).all()
        evidence = [
            EvidencePassage(
                id=chunk.id,
                chunk_id=chunk.id,
                source_type="current_case",
                title="Input judgment",
                citation=None,
                content=chunk.content,
                page_number=chunk.page_start,
                source_metadata_json={"document_id": chunk.document_id, "section": chunk.section_type},
            )
            for chunk in chunks
        ]
    if source_types:
        evidence = [item for item in evidence if item.source_type in source_types]
    if not evidence:
        return []
    corpus = [tokenize(item.content) for item in evidence]
    bm25 = BM25Okapi(corpus)
    bm25_scores = bm25.get_scores(tokenize(query))
    ranked = sorted(zip(evidence, bm25_scores), key=lambda pair: pair[1], reverse=True)[:top_k]
    results = []
    for rank, (item, bm25_score) in enumerate(ranked, start=1):
        results.append({
            "evidence_id": item.id,
            "title": item.title,
            "citation": item.citation,
            "source_type": item.source_type,
            "passage": item.content,
            "page": item.page_number,
            "bm25_score": float(bm25_score),
            "dense_score": 0.0,
            "rrf_score": 1.0 / (60 + rank),
            "reranker_score": 0.0,
            "final_rank": rank,
        })
    return results
