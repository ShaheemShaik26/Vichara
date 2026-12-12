import re


def hierarchical_occlusion(text: str, top_k: int = 10):
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if len(sentence.strip()) > 20]
    ranked = []
    for index, sentence in enumerate(sentences[:top_k]):
        ranked.append({
            "passage_id": f"passage_{index + 1}",
            "text": sentence,
            "section": "unknown",
            "page": 1,
            "importance_score": 0.0,
            "original_probability": None,
            "masked_probability": None,
            "interpretation": "Occlusion is unavailable until a trained prediction checkpoint is loaded.",
        })
    return ranked
