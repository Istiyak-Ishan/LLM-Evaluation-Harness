from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    gemini_api_key: str
    llm_model: str = "gemini-flash-lite-latest"
    log_level: str = "INFO"
    embedding_model: str = "all-MiniLM-L6-v2"

    data_dir: str = "data"
    reports_dir: str = "reports"
    qa_dataset_path: str = "data/raw/qa_pairs.json"


settings = Settings()