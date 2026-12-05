"""Application settings, read from environment variables (see .env.example)."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings
from sqlalchemy import URL

from app.ingest.chunking import parse_strategy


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
    llm_timeout_seconds: float = Field(default=180, gt=0)
    # Price per 1M tokens, for the cost metric in evals; 0 for local models.
    llm_price_in_per_m: float = 0.0
    llm_price_out_per_m: float = 0.0

    # LLM judge for evals; empty values fall back to the LLM settings above.
    judge_base_url: str = ""
    judge_api_key: SecretStr = SecretStr("")
    judge_model: str = ""

    # Source documents: one folder per document with source.mhtml and manifest.json.
    # In docker compose ./data is mounted here read-only.
    data_dir: Path = Path("/data/raw")
    # Chunking strategies to load; in .env as JSON: CHUNKING_STRATEGIES='["article-2000"]'
    chunking_strategies: list[str] = ["fixed-1000-200", "article-2000", "article_header-2000"]
    retrieval_strategy: str = "fixed-1000-200"
    retrieval_limit: int = Field(default=10, ge=10)
    generation_limit: int = Field(default=5, ge=1)
    retrieval_min_score: float = Field(default=0.5, ge=-1, le=1)
    embedding_device: str = "cpu"

    @model_validator(mode="after")
    def _retrieval_settings(self) -> "Settings":
        parse_strategy(self.retrieval_strategy)
        if self.generation_limit > self.retrieval_limit:
            raise ValueError("generation_limit cannot exceed retrieval_limit")
        return self

    @field_validator("chunking_strategies")
    @classmethod
    def _known_strategies(cls, value: list[str]) -> list[str]:
        for strategy_id in value:
            parse_strategy(strategy_id)  # raises ValueError on a typo, at startup
        return value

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

    @property
    def judge_model_name(self) -> str:
        return self.judge_model or self.llm_model


@lru_cache
def get_settings() -> Settings:
    return Settings()
