import os
from typing import Any

import httpx

from llm_eval_harness.config.exceptions import (
    ProviderAuthError,
    ProviderError,
    TransientProviderError,
)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504, 529}
AUTH_STATUS_CODES = {401, 403}


def resolve_api_key(api_key: str | None, api_key_env: str, provider_label: str) -> str:
    """Resolve an API key from explicit value or environment, rejecting placeholder values."""
    key = (api_key or os.getenv(api_key_env) or "").strip()
    if not key or key.startswith("your_") and key.endswith("_here"):
        raise ProviderAuthError(
            f"{provider_label} API key not configured. Set environment variable '{api_key_env}'."
        )
    return key


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


async def post_json(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
    provider_label: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Send an async JSON POST request and classify HTTP/network failures uniformly."""
    client_kwargs: dict[str, Any] = {"timeout": timeout}
    if transport is not None:
        client_kwargs["transport"] = transport

    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
            response = await client.post(url, headers=headers, json=payload)
    except httpx.TimeoutException as exc:
        raise TransientProviderError(
            f"{provider_label} request timed out: {exc}"
        ) from exc
    except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError) as exc:
        raise TransientProviderError(
            f"{provider_label} network error: {exc}"
        ) from exc
    except httpx.HTTPError as exc:
        raise ProviderError(f"{provider_label} HTTP client error: {exc}") from exc

    if response.status_code in AUTH_STATUS_CODES:
        raise ProviderAuthError(
            f"{provider_label} authentication failed ({response.status_code}): {response.text}"
        )

    if response.status_code in RETRYABLE_STATUS_CODES:
        raise TransientProviderError(
            f"{provider_label} transient HTTP {response.status_code}: {response.text}",
            status_code=response.status_code,
            retry_after=_parse_retry_after(response.headers),
        )

    if response.status_code >= 400:
        raise ProviderError(
            f"{provider_label} HTTP {response.status_code}: {response.text}"
        )

    try:
        return response.json()
    except ValueError as exc:
        raise ProviderError(
            f"{provider_label} returned non-JSON response: {response.text[:200]}"
        ) from exc
