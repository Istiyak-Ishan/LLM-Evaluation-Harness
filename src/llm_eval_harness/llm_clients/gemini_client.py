import asyncio

from llm_eval_harness.config.settings import settings
from llm_eval_harness.llm_clients.base import BaseLLMClient, LLMResponse
from llm_eval_harness.providers.base import NO_CONTEXT_SYSTEM_PROMPT, WITH_CONTEXT_SYSTEM_PROMPT
from llm_eval_harness.providers.gemini import GeminiProvider


class GeminiClient(BaseLLMClient):
    """Backward-compatible wrapper around GeminiProvider."""

    def __init__(self, model: str | None = None):
        self.model = model or settings.llm_model
        self._provider = GeminiProvider(model=self.model)

    def query(self, question: str, context: str | None = None) -> LLMResponse:
        return asyncio.run(self.aquery(question, context=context))

    async def aquery(self, question: str, context: str | None = None) -> LLMResponse:
        return await self._provider.aquery(question, context=context)


__all__ = [
    "GeminiClient",
    "NO_CONTEXT_SYSTEM_PROMPT",
    "WITH_CONTEXT_SYSTEM_PROMPT",
]
