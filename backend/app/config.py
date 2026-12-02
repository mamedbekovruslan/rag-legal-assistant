"""Application settings, read from environment variables (see .env.example)."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings
from sqlalchemy import URL


class Settings(BaseSettings):
    postgres_user: str = "rag"
    postgres_password: SecretStr = SecretStr("")
    postgres_db: str = "rag"
    postgres_host: str = "db"
    postgres_port: int = 5432

    # LLM is optional: without it the app still starts, only generation is disabled.
    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")  # empty is valid for local Ollama
    llm_model: str = ""

    @property
    def database_url(self) -> URL:
        return URL.create(
            drivername="postgresql+asyncpg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_base_url and self.llm_model)


@lru_cache
def get_settings() -> Settings:
    return Settings()
