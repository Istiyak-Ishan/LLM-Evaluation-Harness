import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError

from llm_eval_harness.config.exceptions import ConfigError
from llm_eval_harness.config.settings import settings


def _slugify(value: str) -> str:
    """Convert a model identifier into a filesystem-safe slug."""
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_") or "model"


class ModelConfig(BaseModel):
    """Configuration for a single candidate or judge model."""

    provider: str = "gemini"
    model: str
    name: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout: float | None = None
    max_retries: int | None = None
    extra_headers: dict[str, str] = Field(default_factory=dict)
    cost_per_1m_input_tokens: float | None = None
    cost_per_1m_output_tokens: float | None = None
    options: dict[str, Any] = Field(default_factory=dict)

    @property
    def run_id(self) -> str:
        """Human-readable identifier distinguishing candidate runs."""
        return self.name or f"{self.provider}/{self.model}"

    @property
    def slug(self) -> str:
        """Filesystem-safe identifier for per-model artifact directories."""
        return _slugify(self.name or f"{self.provider}_{self.model}")


class ExecutionConfig(BaseModel):
    """Runtime concurrency, resilience, caching, and statistical configuration."""

    max_concurrency: int = Field(default=5, ge=1)
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=5, ge=0)
    retry_base_delay: float = Field(default=1.0, ge=0.0)
    retry_max_delay: float = Field(default=60.0, ge=0.0)
    requests_per_minute: float | None = Field(default=None, gt=0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    use_cache: bool = True
    cache_dir: str = settings.eval_cache_dir
    bootstrap_resamples: int = Field(default=1000, ge=10)
    bootstrap_seed: int = 42


class HarnessConfig(BaseModel):
    """Top-level evaluation harness configuration."""

    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    candidates: list[ModelConfig] = Field(default_factory=list)
    judge: ModelConfig | None = None

    def resolved_judge(self) -> ModelConfig:
        """Return explicit judge config, or fall back cleanly for legacy configs."""
        if self.judge is not None:
            return self.judge
        if self.candidates:
            first = self.candidates[0]
            return ModelConfig(
                provider=first.provider,
                model=first.model,
                base_url=first.base_url,
                api_key_env=first.api_key_env,
                temperature=0.0,
                options=dict(first.options),
            )
        return ModelConfig(provider="gemini", model=settings.llm_model)


def _default_harness_config() -> HarnessConfig:
    """Build backward-compatible default configuration using global settings."""
    default_model = ModelConfig(provider="gemini", model=settings.llm_model)
    return HarnessConfig(
        execution=ExecutionConfig(),
        candidates=[default_model],
        judge=default_model,
    )


def load_harness_config(config_path: str | Path | None = None) -> HarnessConfig:
    """Load YAML evaluation config while staying compatible with empty/legacy configs."""
    resolved_path = Path(config_path or settings.eval_config_path)
    if not resolved_path.exists():
        if config_path is not None:
            raise ConfigError(f"Config file not found: {resolved_path}")
        return _default_harness_config()

    raw_text = resolved_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return _default_harness_config()

    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {resolved_path}: {exc}") from exc

    if not data:
        return _default_harness_config()
    if not isinstance(data, dict):
        raise ConfigError(f"Config root must be a YAML mapping in {resolved_path}")

    # Support legacy single-model YAML style: {provider: ..., model: ...}
    normalized = dict(data)
    if "candidates" not in normalized:
        if "model" in normalized or "provider" in normalized:
            normalized["candidates"] = [
                {
                    "provider": normalized.pop("provider", "gemini"),
                    "model": normalized.pop("model", settings.llm_model),
                }
            ]
        else:
            normalized["candidates"] = [{"provider": "gemini", "model": settings.llm_model}]

    try:
        config = HarnessConfig(**normalized)
    except ValidationError as exc:
        raise ConfigError(f"Invalid harness config in {resolved_path}: {exc}") from exc

    if not config.candidates:
        raise ConfigError(f"Config must define at least one candidate model: {resolved_path}")

    return config


def apply_cli_overrides(
    config: HarnessConfig,
    *,
    provider: str | None = None,
    model: str | None = None,
    judge_provider: str | None = None,
    judge_model: str | None = None,
    use_cache: bool | None = None,
    max_concurrency: int | None = None,
) -> HarnessConfig:
    """Return a copy of HarnessConfig with explicit CLI overrides applied."""
    updated = config.model_copy(deep=True)

    if use_cache is not None:
        updated.execution.use_cache = use_cache
    if max_concurrency is not None:
        updated.execution.max_concurrency = max_concurrency

    if provider is not None or model is not None:
        base_candidate = updated.candidates[0]
        target_provider = provider or base_candidate.provider
        default_model = (
            "mock-default"
            if target_provider == "mock" and model is None and base_candidate.provider != "mock"
            else (model or base_candidate.model)
        )
        updated.candidates = [
            ModelConfig(
                provider=target_provider,
                model=default_model,
                name=None,
                temperature=base_candidate.temperature,
                max_tokens=base_candidate.max_tokens,
                timeout=base_candidate.timeout,
                max_retries=base_candidate.max_retries,
            )
        ]
        # Keep judge aligned with --provider mock in zero-key CLI runs unless explicitly overridden
        if (
            target_provider == "mock"
            and judge_provider is None
            and (updated.judge is None or updated.judge.provider != "mock")
        ):
            updated.judge = ModelConfig(provider="mock", model="mock-judge")

    if judge_provider is not None or judge_model is not None:
        base_judge = updated.resolved_judge()
        updated.judge = ModelConfig(
            provider=judge_provider or base_judge.provider,
            model=judge_model or base_judge.model,
            base_url=None
            if judge_provider and judge_provider != base_judge.provider
            else base_judge.base_url,
            api_key_env=None
            if judge_provider and judge_provider != base_judge.provider
            else base_judge.api_key_env,
        )

    return updated
