from abc import ABC, abstractmethod
from pydantic import BaseModel


class LLMResponse(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class BaseLLMClient(ABC):
    @abstractmethod
    def query(self, question: str, context: str | None = None) -> LLMResponse:
        """Query the LLM with an optional context. If context is None, ask without grounding."""
        raise NotImplementedError

    @abstractmethod
    async def aquery(self, question: str, context: str | None = None) -> LLMResponse:
        """Async version of query()."""
        raise NotImplementedError