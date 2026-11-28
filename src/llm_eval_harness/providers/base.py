import asyncio
import random
import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, model_validator

from llm_eval_harness.config.exceptions import (
    LLMClientError,
    ProviderAuthError,
    ProviderError,
    TransientProviderError,
)
from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.providers.pricing import estimate_cost_usd

NO_CONTEXT_SYSTEM_PROMPT = (
    "Answer the question directly and concisely using only your own knowledge."
)

WITH_CONTEXT_SYSTEM_PROMPT = (
    "Answer the question using ONLY the provided context. "
    "If the context does not contain the answer, respond exactly: 'Not stated in the context.' "
    "Do not use outside knowledge."
)


class LLMResponse(BaseModel):
    """Standardized response returned by every LLM provider."""

    text: str
    model: str
    provider: str = "unknown"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    cached: bool = False

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_token_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            normalized = dict(data)
            if "prompt_tokens" not in normalized and "input_tokens" in normalized:
                normalized["prompt_tokens"] = normalized.pop("input_tokens")
            if "completion_tokens" not in normalized and "output_tokens" in normalized:
                normalized["completion_tokens"] = normalized.pop("output_tokens")
            return normalized
        return data

    @property
    def input_tokens(self) -> int:
        """Backward-compatible alias for prompt_tokens."""
        return self.prompt_tokens

    @property
    def output_tokens(self) -> int:
        """Backward-compatible alias for completion_tokens."""
        return self.completion_tokens


class BaseLLMProvider(ABC):
    """Async provider interface with built-in timeouts, retries, latency, and cost tracking."""

    provider_name: str = "base"

    def __init__(
        self,
        model: str,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout: float = 60.0,
        max_retries: int = 5,
        retry_base_delay: float = 1.0,
        retry_max_delay: float = 60.0,
        cost_per_1m_input_tokens: float | None = None,
        cost_per_1m_output_tokens: float | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.retry_max_delay = retry_max_delay
        self.cost_per_1m_input_tokens = cost_per_1m_input_tokens
        self.cost_per_1m_output_tokens = cost_per_1m_output_tokens

    @abstractmethod
    async def _send(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        temperature: float,
        max_tokens: int | None,
    ) -> LLMResponse:
        """Execute one provider-specific async generation attempt."""
        raise NotImplementedError

    def _compute_backoff_delay(
        self,
        attempt: int,
        retry_after: float | None = None,
    ) -> float:
        exp_delay = min(self.retry_max_delay, self.retry_base_delay * (2**attempt))
        # Half-to-full jitter prevents synchronized thundering herds on 429s
        jittered = random.uniform(0.5 * exp_delay, exp_delay) if exp_delay > 0 else 0.0
        if retry_after is not None and retry_after > 0:
            return min(self.retry_max_delay, max(jittered, retry_after))
        return jittered

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> LLMResponse:
        """Generate a response with bounded timeouts and exponential backoff with jitter."""
        effective_temp = self.temperature if temperature is None else temperature
        effective_max_tokens = self.max_tokens if max_tokens is None else max_tokens
        effective_timeout = self.timeout if timeout is None else timeout

        last_exc: Exception | None = None
        total_attempts = self.max_retries + 1
        started = time.perf_counter()

        for attempt in range(total_attempts):
            try:
                response = await asyncio.wait_for(
                    self._send(
                        prompt,
                        system_prompt,
                        temperature=effective_temp,
                        max_tokens=effective_max_tokens,
                    ),
                    timeout=effective_timeout,
                )
                elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
                latency_ms = response.latency_ms if response.latency_ms > 0 else elapsed_ms
                cost_usd = (
                    response.estimated_cost_usd
                    if response.estimated_cost_usd > 0
                    else estimate_cost_usd(
                        response.provider or self.provider_name,
                        response.model or self.model,
                        response.prompt_tokens,
                        response.completion_tokens,
                        input_rate_per_1m=self.cost_per_1m_input_tokens,
                        output_rate_per_1m=self.cost_per_1m_output_tokens,
                    )
                )
                return response.model_copy(
                    update={
                        "provider": response.provider or self.provider_name,
                        "model": response.model or self.model,
                        "latency_ms": latency_ms,
                        "estimated_cost_usd": cost_usd,
                        "cached": False,
                    }
                )
            except ProviderAuthError:
                raise
            except (TransientProviderError, TimeoutError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                retry_after = exc.retry_after if isinstance(exc, TransientProviderError) else None
                delay = self._compute_backoff_delay(attempt, retry_after=retry_after)
                logger.warning(
                    f"[{self.provider_name}:{self.model}] Transient error on attempt "
                    f"{attempt + 1}/{total_attempts}: {exc}. Retrying in {delay:.2f}s"
                )
                if delay > 0:
                    await asyncio.sleep(delay)
            except LLMClientError:
                raise
            except Exception as exc:
                raise LLMClientError(
                    f"[{self.provider_name}:{self.model}] Provider call failed: {exc}"
                ) from exc

        raise ProviderError(
            f"[{self.provider_name}:{self.model}] Failed after {total_attempts} attempts: {last_exc}"
        ) from last_exc

    async def aquery(self, question: str, context: str | None = None) -> LLMResponse:
        """Backward-compatible QA prompt helper matching legacy client semantics."""
        if context:
            system_prompt = WITH_CONTEXT_SYSTEM_PROMPT
            user_prompt = f"Context:\n{context}\n\nQuestion:\n{question}"
        else:
            system_prompt = NO_CONTEXT_SYSTEM_PROMPT
            user_prompt = question
        return await self.generate(user_prompt, system_prompt=system_prompt)
