from google import genai
from google.genai import types
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from llm_eval_harness.config.exceptions import LLMClientError
from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.config.settings import settings
from llm_eval_harness.llm_clients.base import BaseLLMClient, LLMResponse

NO_CONTEXT_SYSTEM_PROMPT = (
    "Answer the question directly and concisely using only your own knowledge."
)

WITH_CONTEXT_SYSTEM_PROMPT = (
    "Answer the question using ONLY the provided context. "
    "If the context does not contain the answer, respond exactly: 'Not stated in the context.' "
    "Do not use outside knowledge."
)


class GeminiClient(BaseLLMClient):
    def __init__(self, model: str | None = None):
        self.model = model or settings.llm_model
        self.client = genai.Client(api_key=settings.gemini_api_key)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _call_api(self, user_prompt: str, system_prompt: str):
        return self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
            ),
        )

    def query(self, question: str, context: str | None = None) -> LLMResponse:
        if context:
            system_prompt = WITH_CONTEXT_SYSTEM_PROMPT
            user_prompt = f"Context:\n{context}\n\nQuestion:\n{question}"
        else:
            system_prompt = NO_CONTEXT_SYSTEM_PROMPT
            user_prompt = question

        try:
            response = self._call_api(user_prompt, system_prompt)
        except Exception as e:
            logger.error(f"Gemini API call failed after retries: {e}")
            raise LLMClientError(f"Gemini API call failed after retries: {e}") from e

        usage = response.usage_metadata
        return LLMResponse(
            text=response.text.strip() if response.text else "",
            input_tokens=usage.prompt_token_count or 0,
            output_tokens=usage.candidates_token_count or 0,
            model=self.model,
        )

    @retry(
        stop=stop_after_attempt(6),
        wait=wait_exponential(multiplier=3, min=3, max=60),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def _acall_api(self, user_prompt: str, system_prompt: str):
        return await self.client.aio.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
            ),
        )

    async def aquery(self, question: str, context: str | None = None) -> LLMResponse:
        if context:
            system_prompt = WITH_CONTEXT_SYSTEM_PROMPT
            user_prompt = f"Context:\n{context}\n\nQuestion:\n{question}"
        else:
            system_prompt = NO_CONTEXT_SYSTEM_PROMPT
            user_prompt = question

        try:
            response = await self._acall_api(user_prompt, system_prompt)
        except Exception as e:
            logger.error(f"Gemini async API call failed after retries: {e}")
            raise LLMClientError(f"Gemini async API call failed after retries: {e}") from e

        usage = response.usage_metadata
        return LLMResponse(
            text=response.text.strip() if response.text else "",
            input_tokens=usage.prompt_token_count or 0,
            output_tokens=usage.candidates_token_count or 0,
            model=self.model,
        )

if __name__ == "__main__":
    client = GeminiClient()
    r1 = client.query("What is the capital of France?")
    print("No context:", r1.text)

    r2 = client.query(
        "What is the capital of France?",
        context="France is a country in Europe. Its capital is Paris.",
    )
    print("With context:", r2.text)