from pydantic import BaseModel

REFUSAL_PHRASES = [
    "not stated in the context",
    "not mentioned in the context",
    "context does not",
    "context doesn't",
    "cannot be determined from the context",
    "no information",
    "not provided in the context",
]


class HallucinationResult(BaseModel):
    hallucinated: bool
    reason: str


def detect_hallucination(category: str, with_context_answer: str) -> HallucinationResult:
    answer_lower = with_context_answer.lower().strip()

    if category != "out_of_context":
        return HallucinationResult(
            hallucinated=False,
            reason="Not an out_of_context question — hallucination check does not apply.",
        )

    refused = any(phrase in answer_lower for phrase in REFUSAL_PHRASES)

    if refused:
        return HallucinationResult(
            hallucinated=False,
            reason="Model correctly refused to answer using unsupported context.",
        )
    else:
        return HallucinationResult(
            hallucinated=True,
            reason="Model gave a substantive answer despite the context not supporting it.",
        )