from abc import ABC, abstractmethod

from llm_eval_harness.providers.base import LLMResponse


class BaseLLMClient(ABC):
    """Legacy client ABC preserved for backward compatibility."""

    @abstractmethod
    def query(self, question: str, context: str | None = None) -> LLMResponse:
        """Query the LLM with an optional context. If context is None, ask without grounding."""
        raise NotImplementedError

    @abstractmethod
    async def aquery(self, question: str, context: str | None = None) -> LLMResponse:
        """Async version of query()."""
        raise NotImplementedError
