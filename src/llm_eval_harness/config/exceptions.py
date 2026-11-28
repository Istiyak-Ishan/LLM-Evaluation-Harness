class LLMEvalHarnessError(Exception):
    """Base exception for all harness errors."""


class ConfigError(LLMEvalHarnessError):
    """Raised when configuration is invalid or missing."""


class DatasetError(LLMEvalHarnessError):
    """Raised when QA dataset is malformed or missing."""


class LLMClientError(LLMEvalHarnessError):
    """Raised when the LLM API call fails."""


class ProviderError(LLMClientError):
    """Base exception for multi-provider execution errors."""


class ProviderAuthError(ProviderError):
    """Raised when provider credentials are missing or rejected."""


class TransientProviderError(ProviderError):
    """Raised on transient 429/5xx/timeout errors eligible for retry."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class ScoringError(LLMEvalHarnessError):
    """Raised when scoring/evaluation logic fails."""
