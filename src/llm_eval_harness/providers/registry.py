from dataclasses import dataclass, field
from typing import Any

from llm_eval_harness.config.exceptions import ConfigError
from llm_eval_harness.config.harness_config import ExecutionConfig, ModelConfig
from llm_eval_harness.providers.anthropic import AnthropicProvider
from llm_eval_harness.providers.base import BaseLLMProvider
from llm_eval_harness.providers.gemini import GeminiProvider
from llm_eval_harness.providers.mock import MockProvider
from llm_eval_harness.providers.ollama import OllamaProvider
from llm_eval_harness.providers.openai_compatible import OpenAICompatibleProvider


@dataclass(frozen=True)
class ProviderRegistration:
    """Entry binding a provider name to its class and preset defaults."""

    provider_cls: type[BaseLLMProvider]
    defaults: dict[str, Any] = field(default_factory=dict)


class ProviderRegistry:
    """YAML-driven registry/factory for instantiating LLM providers."""

    _registry: dict[str, ProviderRegistration] = {}

    @classmethod
    def register(
        cls,
        name: str,
        provider_cls: type[BaseLLMProvider],
        defaults: dict[str, Any] | None = None,
    ) -> None:
        cls._registry[name.strip().lower()] = ProviderRegistration(
            provider_cls=provider_cls,
            defaults=dict(defaults or {}),
        )

    @classmethod
    def list_providers(cls) -> list[str]:
        return sorted(cls._registry.keys())

    @classmethod
    def create(
        cls,
        model_config: ModelConfig,
        execution: ExecutionConfig | None = None,
    ) -> BaseLLMProvider:
        key = model_config.provider.strip().lower()
        registration = cls._registry.get(key)
        if registration is None:
            available = ", ".join(cls.list_providers())
            raise ConfigError(
                f"Unknown provider '{model_config.provider}'. Available providers: {available}"
            )

        exec_cfg = execution or ExecutionConfig()
        kwargs: dict[str, Any] = {
            **registration.defaults,
            **model_config.options,
            "temperature": (
                model_config.temperature
                if model_config.temperature is not None
                else exec_cfg.temperature
            ),
            "max_tokens": model_config.max_tokens,
            "timeout": (
                model_config.timeout
                if model_config.timeout is not None
                else exec_cfg.timeout_seconds
            ),
            "max_retries": (
                model_config.max_retries
                if model_config.max_retries is not None
                else exec_cfg.max_retries
            ),
            "retry_base_delay": exec_cfg.retry_base_delay,
            "retry_max_delay": exec_cfg.retry_max_delay,
            "cost_per_1m_input_tokens": model_config.cost_per_1m_input_tokens,
            "cost_per_1m_output_tokens": model_config.cost_per_1m_output_tokens,
        }

        if model_config.base_url is not None:
            kwargs["base_url"] = model_config.base_url
        if model_config.api_key_env is not None:
            kwargs["api_key_env"] = model_config.api_key_env
        if model_config.extra_headers:
            kwargs["extra_headers"] = model_config.extra_headers

        return registration.provider_cls(model=model_config.model, **kwargs)


def _register_builtin_providers() -> None:
    ProviderRegistry.register("gemini", GeminiProvider)
    ProviderRegistry.register(
        "openai",
        OpenAICompatibleProvider,
        defaults={
            "provider_name": "openai",
            "base_url": "https://api.openai.com/v1",
            "api_key_env": "OPENAI_API_KEY",
        },
    )
    ProviderRegistry.register(
        "groq",
        OpenAICompatibleProvider,
        defaults={
            "provider_name": "groq",
            "base_url": "https://api.groq.com/openai/v1",
            "api_key_env": "GROQ_API_KEY",
        },
    )
    ProviderRegistry.register(
        "openrouter",
        OpenAICompatibleProvider,
        defaults={
            "provider_name": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key_env": "OPENROUTER_API_KEY",
        },
    )
    ProviderRegistry.register(
        "openai_compatible",
        OpenAICompatibleProvider,
        defaults={"provider_name": "openai_compatible"},
    )
    ProviderRegistry.register("anthropic", AnthropicProvider)
    ProviderRegistry.register("ollama", OllamaProvider)
    ProviderRegistry.register("mock", MockProvider)


_register_builtin_providers()


def create_provider(
    model_config: ModelConfig,
    execution: ExecutionConfig | None = None,
) -> BaseLLMProvider:
    """Convenience wrapper around ProviderRegistry.create."""
    return ProviderRegistry.create(model_config, execution=execution)
