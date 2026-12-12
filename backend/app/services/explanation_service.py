from pydantic import BaseModel, Field


class InfluentialFactor(BaseModel):
    factor: str
    passage_ids: list[str] = Field(default_factory=list)
    importance_scores: list[float] = Field(default_factory=list)


class StructuredExplanation(BaseModel):
    case_overview: str
    legal_issues: list[str] = Field(default_factory=list)
    predicted_outcome: str | None
    key_influential_factors: list[InfluentialFactor] = Field(default_factory=list)
    statutory_analysis: list[dict] = Field(default_factory=list)
    precedent_analysis: list[dict] = Field(default_factory=list)
    overall_explanation: str
    uncertainty: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def generate_explanation(case_title: str, facts: str, prediction, passages):
    data = StructuredExplanation(
        case_overview=facts[:1000] or f"Analysis of {case_title}.",
        legal_issues=[],
        predicted_outcome=prediction.get("predicted_outcome"),
        overall_explanation="No evidence-grounded prediction is available. Any explanation must be reviewed after a trained checkpoint and genuine legal evidence are configured.",
        uncertainty=["Prediction unavailable", "No model checkpoint loaded"],
        limitations=[
            "Research decision-support only",
            "Not legal advice",
            "No trained ILDC checkpoint was supplied",
            "No verified legal corpus was supplied",
        ],
    )
    return data
