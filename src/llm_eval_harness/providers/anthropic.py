from typing import Any

import httpx

from llm_eval_harness.providers.base import BaseLLMProvider, LLMResponse
from llm_eval_harness.providers.http_client import post_json, resolve_api_key


class AnthropicProvider(BaseLLMProvider):
    """Async Anthropic Messages API provider."""

    provider_name = "anthropic"

    def __init__(
        self,
        model: str = "claude-3-5-haiku-latest",
        *,
        base_url: str = "https://api.anthropic.com",
        api_key_env: str = "ANTHROPIC_API_KEY",
        api_key: str | None = None,
        anthropic_version: str = "2023-06-01",
        default_max_tokens: int = 1024,
        extra_headers: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.api_key = api_key
        self.anthropic_version = anthropic_version
        self.default_max_tokens = default_max_tokens
        self.extra_headers = dict(extra_headers or {})
        self._transport = transport

    async def _send(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        temperature: float,
        max_tokens: int | None,
    ) -> LLMResponse:
        key = resolve_api_key(self.api_key, self.api_key_env, "Anthropic")
        headers = {
            "x-api-key": key,
            "anthropic-version": self.anthropic_version,
            "content-type": "application/json",
            **self.extra_headers,
        }

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens if max_tokens is not None else self.default_max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            payload["system"] = system_prompt

        data = await post_json(
            f"{self.base_url}/v1/messages",
            headers=headers,
            payload=payload,
            timeout=self.timeout,
            provider_label="Anthropic",
            transport=self._transport,
        )

        content_blocks = data.get("content") or []
        text = "".join(
            block.get("text", "")
            for block in content_blocks
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
        usage = data.get("usage") or {}

        return LLMResponse(
            text=text,
            model=data.get("model") or self.model,
            provider=self.provider_name,
            prompt_tokens=int(usage.get("input_tokens") or 0),
            completion_tokens=int(usage.get("output_tokens") or 0),
        )
