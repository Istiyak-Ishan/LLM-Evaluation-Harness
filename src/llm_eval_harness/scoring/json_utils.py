import asyncio
import json
import re
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from llm_eval_harness.cache.disk_cache import DiskResponseCache
from llm_eval_harness.config.exceptions import ScoringError
from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.providers.base import BaseLLMProvider, LLMResponse
from llm_eval_harness.query_engine.batch_runner import generate_with_cache

TModel = TypeVar("TModel", bound=BaseModel)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_candidates(raw_text: str) -> list[tuple[str, str]]:
    """Yield candidate JSON substrings ordered from strictest to most resilient."""
    stripped = raw_text.strip()
    candidates: list[tuple[str, str]] = []
    if stripped:
        candidates.append(("json", stripped))

    for match in _FENCE_RE.finditer(stripped):
        inner = match.group(1).strip()
        if inner:
            candidates.append(("fenced_json", inner))

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch == "{":
            try:
                obj, end = decoder.raw_decode(stripped, idx)
                if isinstance(obj, dict):
                    candidates.append(("extracted_json", stripped[idx:end]))
            except json.JSONDecodeError:
                continue
    return candidates


def parse_pydantic_json(
    raw_text: str,
    model_cls: type[TModel],
    *,
    normalizer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[TModel, str]:
    """Parse and validate a Pydantic model from raw text with resilient JSON extraction."""
    last_error: Exception | None = None
    for method, candidate in extract_json_candidates(raw_text):
        try:
            data = json.loads(candidate)
            if not isinstance(data, dict):
                continue
            if normalizer is not None:
                data = normalizer(data)
            return model_cls.model_validate(data), method
        except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
            last_error = exc
            continue
    raise ValueError(f"Could not extract valid {model_cls.__name__} JSON: {last_error}")


async def generate_structured_output(
    client: Any,
    prompt: str,
    model_cls: type[TModel],
    *,
    normalizer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    legacy_fallback: Callable[[str], TModel | None] | None = None,
    max_parse_retries: int = 2,
    semaphore: asyncio.Semaphore | None = None,
    cache: DiskResponseCache | None = None,
    rate_limiter: Any | None = None,
) -> tuple[TModel, LLMResponse | None, str]:
    """Invoke a provider and validate structured JSON output, retrying on malformed responses."""
    if not isinstance(client, BaseLLMProvider):
        response = await client.aquery(prompt)
        llm_resp = response if isinstance(response, LLMResponse) else None
        raw_text = response.text
        try:
            parsed, method = parse_pydantic_json(raw_text, model_cls, normalizer=normalizer)
            return parsed, llm_resp, method
        except ValueError as exc:
            if legacy_fallback is not None:
                fallback = legacy_fallback(raw_text)
                if fallback is not None:
                    return fallback, llm_resp, "legacy_text"
            raise ScoringError(
                f"Malformed structured output from legacy client for {model_cls.__name__}: {raw_text[:200]}"
            ) from exc

    current_prompt = prompt
    last_raw = ""
    last_exc: Exception | None = None

    for attempt in range(max_parse_retries + 1):
        # Bypass disk cache on retry attempts so stale malformed outputs aren't replayed
        active_cache = cache if attempt == 0 else None
        response = await generate_with_cache(
            client,
            current_prompt,
            semaphore=semaphore,
            cache=active_cache,
            rate_limiter=rate_limiter,
        )
        last_raw = response.text
        try:
            parsed, method = parse_pydantic_json(last_raw, model_cls, normalizer=normalizer)
            return parsed, response, method
        except ValueError as exc:
            last_exc = exc
            if attempt < max_parse_retries:
                logger.warning(
                    f"[{client.provider_name}:{client.model}] Malformed {model_cls.__name__} JSON "
                    f"(attempt {attempt + 1}/{max_parse_retries + 1}); retrying with strict JSON repair prompt."
                )
                current_prompt = (
                    f"{prompt}\n\n"
                    "IMPORTANT: Your previous response was invalid or malformed JSON. "
                    "Respond with ONLY one valid JSON object matching the exact requested keys, with no markdown or extra commentary."
                )

    if legacy_fallback is not None:
        fallback = legacy_fallback(last_raw)
        if fallback is not None:
            return fallback, response, "legacy_text"

    raise ScoringError(
        f"Failed to parse valid {model_cls.__name__} JSON after {max_parse_retries + 1} attempts: "
        f"{last_exc}. Raw output: {last_raw[:200]}"
    )
