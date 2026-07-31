from dataclasses import dataclass, field

from llm_eval_harness.llm_clients.base import LLMResponse
from llm_eval_harness.config.logging_config import logger


@dataclass
class UsageTracker:
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_calls: int = 0
    history: list[LLMResponse] = field(default_factory=list)

    def record(self, response: LLMResponse) -> None:
        self.total_input_tokens += response.input_tokens
        self.total_output_tokens += response.output_tokens
        self.total_calls += 1
        self.history.append(response)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    def summary(self) -> dict:
        return {
            "total_calls": self.total_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
        }

    def log_summary(self) -> None:
        s = self.summary()
        logger.info(
            f"Usage — calls: {s['total_calls']}, "
            f"input: {s['total_input_tokens']}, "
            f"output: {s['total_output_tokens']}, "
            f"total: {s['total_tokens']}"
        )


if __name__ == "__main__":
    from llm_eval_harness.llm_clients.gemini_client import GeminiClient

    client = GeminiClient()
    tracker = UsageTracker()

    r1 = client.query("What is the capital of France?")
    tracker.record(r1)

    r2 = client.query(
        "What is the capital of France?",
        context="France is a country in Europe. Its capital is Paris.",
    )
    tracker.record(r2)

    tracker.log_summary()