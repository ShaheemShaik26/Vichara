from pathlib import Path
import joblib
import re
import numpy as np
from ..config import settings


REPAIR_MAP = {
    "companyrt": "court",
    "companystitution": "constitution",
    "companyviction": "conviction",
    "companytract": "contract",
    "companyld": "could",
    "companynected": "connected",
    "companyduct": "conduct",
}


def prepare_text(case_text, preprocessing):
    if preprocessing != "repaired":
        return case_text
    pattern = re.compile(
        r"\b(" + "|".join(sorted(REPAIR_MAP, key=len, reverse=True)) + r")\b",
        flags=re.IGNORECASE,
    )
    return pattern.sub(
        lambda match: REPAIR_MAP[match.group(0).casefold()],
        str(case_text),
    )


def predict(case_text: str, model_name: str = ""):
    model_name = model_name or settings.prediction_model
    model_dir = Path(settings.model_dir)
    checkpoint = model_dir / "prediction" / f"{model_name}.joblib"
    if not checkpoint.exists():
        return {
            "predicted_outcome": None,
            "probabilities": {"ALLOWED": None, "DISMISSED": None},
            "model_name": model_name,
            "model_version": "not_trained",
            "warnings": [
                "No trained prediction checkpoint is configured. Prediction is unavailable; no result was fabricated.",
                "Configure a licensed ILDC checkpoint under storage/checkpoints/prediction."
            ],
            "model_available": False,
        }
    artifact = joblib.load(checkpoint)
    vectorizer = artifact["vectorizer"]
    model = artifact["model"]
    model_version = artifact.get("model_version", "tfidf-logistic-v1")
    prepared_text = prepare_text(case_text, artifact.get("preprocessing"))
    features = vectorizer.transform([prepared_text])
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
    else:
        scores = model.decision_function(features)
        scores = np.asarray(scores).reshape(-1)
        if scores.size == 1:
            scores = np.asarray([[-scores[0], scores[0]]])
        else:
            scores = np.asarray([scores])
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probabilities = (exp_scores / exp_scores.sum(axis=1, keepdims=True))[0]
    outcome_probabilities = {}
    for label, probability in zip(model.classes_, probabilities):
        normalized_label = str(label).strip().upper()
        if normalized_label in {"ACCEPTED", "ALLOWED"}:
            outcome_probabilities["ALLOWED"] = float(probability)
        elif normalized_label in {"REJECTED", "DISMISSED"}:
            outcome_probabilities["DISMISSED"] = float(probability)
    if set(outcome_probabilities) != {"ALLOWED", "DISMISSED"}:
        return {
            "predicted_outcome": None,
            "probabilities": {"ALLOWED": None, "DISMISSED": None},
            "model_name": model_name,
            "model_version": "invalid_label_mapping",
            "warnings": [f"Checkpoint classes cannot be mapped to ALLOWED/DISMISSED: {list(model.classes_)}"],
            "model_available": False,
        }
    predicted_outcome = max(outcome_probabilities, key=outcome_probabilities.get)
    return {
        "predicted_outcome": predicted_outcome,
        "probabilities": outcome_probabilities,
        "model_name": model_name,
        "model_version": model_version,
        "warnings": [
            "Probability scores are uncalibrated model scores, not calibrated confidence estimates.",
            "CJPE uses full judgments, including possible outcome text; this model is retrospective and is not suitable for pre-judgment outcome prediction.",
        ],
        "model_available": True,
    }
