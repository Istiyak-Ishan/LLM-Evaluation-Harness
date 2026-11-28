from dataclasses import dataclass, field

from llm_eval_harness.config.logging_config import logger
from llm_eval_harness.providers.base import LLMResponse


@dataclass
class UsageTracker:
    """Tracks token usage, latency, cache hits, and estimated USD cost."""

    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_calls: int = 0
    cached_calls: int = 0
    uncached_calls: int = 0
    total_cost_usd: float = 0.0
    saved_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    history: list[LLMResponse] = field(default_factory=list)

    def record(self, response: LLMResponse) -> None:
        self.total_prompt_tokens += response.prompt_tokens
        self.total_completion_tokens += response.completion_tokens
        self.total_calls += 1
        if response.cached:
            self.cached_calls += 1
            self.saved_cost_usd += response.estimated_cost_usd
        else:
            self.uncached_calls += 1
            self.total_cost_usd += response.estimated_cost_usd
            self.total_latency_ms += response.latency_ms
        self.history.append(response)

    @property
    def total_input_tokens(self) -> int:
        return self.total_prompt_tokens

    @property
    def total_output_tokens(self) -> int:
        return self.total_completion_tokens

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def avg_latency_ms(self) -> float:
        if self.uncached_calls == 0:
            return 0.0
        return round(self.total_latency_ms / self.uncached_calls, 2)

    def summary(self) -> dict:
        return {
            "total_calls": self.total_calls,
            "uncached_calls": self.uncached_calls,
            "cached_calls": self.cached_calls,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_input_tokens": self.total_prompt_tokens,
            "total_output_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "avg_latency_ms": self.avg_latency_ms,
            "total_cost_usd": round(self.total_cost_usd, 8),
            "saved_cost_usd": round(self.saved_cost_usd, 8),
        }

    def log_summary(self, label: str = "Usage") -> None:
        s = self.summary()
        logger.info(
            f"{label} — calls: {s['total_calls']} (cached: {s['cached_calls']}), "
            f"tokens: {s['total_tokens']} ({s['total_prompt_tokens']} in / {s['total_completion_tokens']} out), "
            f"avg latency: {s['avg_latency_ms']:.1f}ms, "
            f"cost: ${s['total_cost_usd']:.6f}"
        )
