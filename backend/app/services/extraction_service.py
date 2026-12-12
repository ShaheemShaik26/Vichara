import re
from sqlalchemy.orm import Session
from ..models.database_models.models import LegalEntity


CITATION_RE = re.compile(r"\b(?:\(?\d{4}\)?\s*)?\d+\s+[A-Z][A-Za-z.]+\s+\d+(?:\([A-Za-z]+\))?\b")
STATUTE_RE = re.compile(r"\b(?:Article|Section|Sections?|Order|Rule)\s+\d+[A-Za-z]*(?:\([A-Za-z0-9]+\))*", re.I)
CASE_RE = re.compile(r"\b[A-Z][A-Za-z.& ]{2,}(?:\s+v\.?\s+|\s+Vs?\s+)[A-Z][A-Za-z.& ]{2,}\b")


def extract_entities(db: Session, document_id: str, chunks):
    entities = []
    for chunk in chunks:
        text = chunk["content"]
        patterns = [
            ("CITATION", CITATION_RE, text),
            ("STATUTE", STATUTE_RE, text),
            ("PRECEDENT", CASE_RE, text),
        ]
        for entity_type, pattern, source in patterns:
            for match in pattern.finditer(source):
                original = match.group(0).strip()
                entity = {
                    "document_id": document_id,
                    "chunk_id": chunk["id"],
                    "entity_type": entity_type,
                    "original_text": original,
                    "normalized_value": original,
                    "page_number": chunk["page_start"],
                    "extraction_method": "rule_based",
                    "confidence": 0.9,
                }
                entities.append(entity)
    return entities
