import os
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from llm_eval_harness.config.exceptions import (
    ProviderAuthError,
    ProviderError,
    TransientProviderError,
)
from llm_eval_harness.providers.base import BaseLLMProvider, LLMResponse
from llm_eval_harness.providers.http_client import resolve_api_key


class GeminiProvider(BaseLLMProvider):
    """Async Google Gemini provider using google-genai."""

    provider_name = "gemini"

    def __init__(
        self,
        model: str = "gemini-flash-lite-latest",
        *,
        api_key: str | None = None,
        api_key_env: str = "GEMINI_API_KEY",
        client: Any | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)
        self.api_key = api_key
        self.api_key_env = api_key_env
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            key = resolve_api_key(
                self.api_key or os.getenv(self.api_key_env),
                self.api_key_env,
                "Gemini",
            )
            self._client = genai.Client(api_key=key)
        return self._client

    async def _send(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        temperature: float,
        max_tokens: int | None,
    ) -> LLMResponse:
        client = self._get_client()
        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt
        if max_tokens is not None:
            config_kwargs["max_output_tokens"] = max_tokens

        try:
            response = await client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code in {401, 403}:
                raise ProviderAuthError(f"Gemini authentication failed ({code}): {exc}") from exc
            if code == 429 or (isinstance(code, int) and 500 <= code < 600):
                raise TransientProviderError(
                    f"Gemini transient error ({code}): {exc}",
                    status_code=code,
                ) from exc
            raise ProviderError(f"Gemini API error ({code}): {exc}") from exc
        except (TimeoutError, ConnectionError, OSError) as exc:
            raise TransientProviderError(f"Gemini network/timeout error: {exc}") from exc

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = (getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
        completion_tokens = (getattr(usage, "candidates_token_count", 0) or 0) if usage else 0
        raw_text = getattr(response, "text", None) or ""

        return LLMResponse(
            text=raw_text.strip(),
            model=self.model,
            provider=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
