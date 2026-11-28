from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class Category(StrEnum):
    FACTUAL = "factual"
    REASONING = "reasoning"
    NUMERICAL = "numerical"
    OPEN_ENDED = "open_ended"
    OUT_OF_CONTEXT = "out_of_context"
    ADVERSARIAL_UNANSWERABLE = "unanswerable_near_miss"
    CONFLICTING_CONTEXT = "conflicting_context"
    FALSE_PREMISE = "false_premise"
    ADVERSARIAL_GROUNDED = "adversarial_grounded"
    MULTILINGUAL_GROUNDED = "multilingual_grounded"


LanguageCode = Literal["en", "bn", "bn-en"]
DifficultyLevel = Literal["easy", "medium", "hard", "adversarial"]

V2_REQUIRED_FIELDS = (
    "id",
    "question",
    "context",
    "reference_answer",
    "answerable",
    "language",
    "category",
    "difficulty",
)


class QAPair(BaseModel):
    """Unified QA evaluation item supporting v1 JSON and v2 JSONL schemas."""

    id: str = Field(..., min_length=1, description="Unique identifier, e.g. 'qa_001'")
    question: str = Field(..., min_length=1)
    context: str = Field(..., min_length=1)
    reference_answer: str = Field(..., min_length=1)
    ground_truth: str = Field(
        default="", description="Backward-compatible alias for reference_answer"
    )
    answerable: bool = True
    language: LanguageCode = "en"
    category: str = Field(..., min_length=1)
    difficulty: DifficultyLevel = "medium"

    @model_validator(mode="before")
    @classmethod
    def _sync_answer_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        ref = normalized.get("reference_answer")
        gt = normalized.get("ground_truth")
        if ref and not gt:
            normalized["ground_truth"] = ref
        elif gt and not ref:
            normalized["reference_answer"] = gt

        if "answerable" not in normalized or normalized["answerable"] is None:
            cat = str(normalized.get("category", "")).strip().lower()
            normalized["answerable"] = cat not in {
                "out_of_context",
                "unanswerable_near_miss",
                "conflicting_context",
                "false_premise",
            }
        return normalized


class QADataset(BaseModel):
    qa_pairs: list[QAPair]
