"""Model token pricing and cost estimation helpers."""

# (input_usd_per_1m_tokens, output_usd_per_1m_tokens)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # Google Gemini
    "gemini-flash-lite-latest": (0.075, 0.30),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    # OpenAI
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "o3-mini": (1.10, 4.40),
    # Anthropic
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-opus-4-20250514": (15.00, 75.00),
    # Groq-hosted OSS models
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "mixtral-8x7b-32768": (0.24, 0.24),
}

FREE_PROVIDERS = {"ollama", "mock"}


def _lookup_rates(provider: str, model: str) -> tuple[float, float]:
    if provider.lower() in FREE_PROVIDERS:
        return (0.0, 0.0)

    normalized = model.strip().lower()
    if normalized in MODEL_PRICING_PER_1M:
        return MODEL_PRICING_PER_1M[normalized]

    # Strip OpenRouter/provider prefix like "openai/gpt-4o-mini"
    if "/" in normalized:
        suffix = normalized.split("/", 1)[1]
        if suffix in MODEL_PRICING_PER_1M:
            return MODEL_PRICING_PER_1M[suffix]

    for known_model, rates in sorted(
        MODEL_PRICING_PER_1M.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if normalized.startswith(known_model):
            return rates

    return (0.0, 0.0)


def estimate_cost_usd(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    input_rate_per_1m: float | None = None,
    output_rate_per_1m: float | None = None,
) -> float:
    """Estimate request cost in USD from token usage and model pricing."""
    default_in, default_out = _lookup_rates(provider, model)
    in_rate = input_rate_per_1m if input_rate_per_1m is not None else default_in
    out_rate = output_rate_per_1m if output_rate_per_1m is not None else default_out

    cost = (max(0, prompt_tokens) / 1_000_000.0) * in_rate + (
        max(0, completion_tokens) / 1_000_000.0
    ) * out_rate
    return round(cost, 8)
