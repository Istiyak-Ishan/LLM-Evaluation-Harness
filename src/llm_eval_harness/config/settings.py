from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv(override=False)


class Settings(BaseSettings):
    """Global runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    groq_api_key: str | None = None
    openrouter_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"

    llm_model: str = "gemini-flash-lite-latest"
    log_level: str = "INFO"
    embedding_model: str = "all-MiniLM-L6-v2"

    data_dir: str = "data"
    reports_dir: str = "reports"
    qa_dataset_path: str = "data/raw/qa_pairs.json"
    eval_config_path: str = "configs/config.yaml"
    eval_cache_dir: str = ".cache/eval_cache"


settings = Settings()
