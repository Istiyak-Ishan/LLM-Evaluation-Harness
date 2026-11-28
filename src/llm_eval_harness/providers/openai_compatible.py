from typing import Any

import httpx

from llm_eval_harness.config.exceptions import ProviderError
from llm_eval_harness.providers.base import BaseLLMProvider, LLMResponse
from llm_eval_harness.providers.http_client import post_json, resolve_api_key


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "".join(parts).strip()
    return ""


class OpenAICompatibleProvider(BaseLLMProvider):
    """Provider for OpenAI and OpenAI-compatible endpoints (OpenAI, Groq, OpenRouter, etc.)."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        provider_name: str = "openai",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        api_key: str | None = None,
        extra_headers: dict[str, str] | None = None,
        require_api_key: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)
        self.provider_name = provider_name
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.api_key = api_key
        self.extra_headers = dict(extra_headers or {})
        self.require_api_key = require_api_key
        self._transport = transport

    async def _send(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        temperature: float,
        max_tokens: int | None,
    ) -> LLMResponse:
        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        if self.require_api_key and self.api_key_env:
            key = resolve_api_key(self.api_key, self.api_key_env, self.provider_name)
            headers["Authorization"] = f"Bearer {key}"
        elif self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        data = await post_json(
            f"{self.base_url}/chat/completions",
            headers=headers,
            payload=payload,
            timeout=self.timeout,
            provider_label=self.provider_name,
            transport=self._transport,
        )

        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(f"{self.provider_name} returned no choices: {data}")

        message = choices[0].get("message") or {}
        text = _extract_message_text(message.get("content"))
        usage = data.get("usage") or {}

        return LLMResponse(
            text=text,
            model=data.get("model") or self.model,
            provider=self.provider_name,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )
