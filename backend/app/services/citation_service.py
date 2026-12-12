def verify_citation(evidence_id: str, evidence: dict | None):
    if evidence is None:
        return {"status": "INVALID", "details": "Evidence ID does not exist."}
    metadata = evidence.get("source_metadata_json") or evidence
    if evidence.get("source_type") == "current_case":
        return {
            "status": "PARTIALLY_VERIFIED",
            "details": "Passage exists in the uploaded document, but this is not an external or verified legal authority.",
        }
    if evidence.get("citation") or evidence.get("title"):
        return {
            "status": "UNVERIFIED",
            "details": "Source metadata exists, but external citation and source-text verification have not been performed.",
        }
    return {"status": "INVALID", "details": "Insufficient source metadata."}
