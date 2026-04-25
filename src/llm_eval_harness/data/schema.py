from enum import Enum
from pydantic import BaseModel, Field


class Category(str, Enum):
    FACTUAL = "factual"
    REASONING = "reasoning"
    NUMERICAL = "numerical"
    OPEN_ENDED = "open_ended"
    OUT_OF_CONTEXT = "out_of_context"


class QAPair(BaseModel):
    id: str = Field(..., description="Unique identifier, e.g. 'qa_001'")
    question: str
    context: str
    ground_truth: str
    category: Category


class QADataset(BaseModel):
    qa_pairs: list[QAPair]