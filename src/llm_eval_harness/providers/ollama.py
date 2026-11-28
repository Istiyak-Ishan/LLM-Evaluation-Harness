import os
from typing import Any

import httpx

from llm_eval_harness.config.settings import settings
from llm_eval_harness.providers.base import BaseLLMProvider, LLMResponse
from llm_eval_harness.providers.http_client import post_json


class OllamaProvider(BaseLLMProvider):
    """Async provider for local SLMs/LLMs served via Ollama HTTP API."""

    provider_name = "ollama"

    def __init__(
        self,
        model: str = "llama3.2",
        *,
        base_url: str | None = None,
        keep_alive: str | None = None,
        extra_headers: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model=model, **kwargs)
        resolved_base = base_url or os.getenv("OLLAMA_BASE_URL") or settings.ollama_base_url
        self.base_url = resolved_base.rstrip("/")
        self.keep_alive = keep_alive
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
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        options: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive

        headers = {"Content-Type": "application/json", **self.extra_headers}
        data = await post_json(
            f"{self.base_url}/api/chat",
            headers=headers,
            payload=payload,
            timeout=self.timeout,
            provider_label="Ollama",
            transport=self._transport,
        )

        message = data.get("message") or {}
        text = (message.get("content") or data.get("response") or "").strip()

        return LLMResponse(
            text=text,
            model=data.get("model") or self.model,
            provider=self.provider_name,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            estimated_cost_usd=0.0,
        )
