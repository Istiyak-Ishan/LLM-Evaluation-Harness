class LLMEvalHarnessError(Exception):
    """Base exception for all harness errors."""


class ConfigError(LLMEvalHarnessError):
    """Raised when configuration is invalid or missing."""


class DatasetError(LLMEvalHarnessError):
    """Raised when QA dataset is malformed or missing."""


class LLMClientError(LLMEvalHarnessError):
    """Raised when the LLM API call fails."""


class ScoringError(LLMEvalHarnessError):
    """Raised when scoring/evaluation logic fails."""