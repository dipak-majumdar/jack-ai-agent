"""Application settings loaded from environment variables (Pydantic Settings)."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "webidea-ai-support"
    app_env: Literal["development", "test", "staging", "production"] = "development"
    app_debug: bool = False
    app_secret_key: str = Field(default="replace-me", min_length=8)
    log_level: str = "INFO"

    database_url: str = "sqlite+aiosqlite:///./dev.db"
    db_pool_size: int = 5
    db_max_overflow: int = 5

    cors_allowed_origins: str = "https://webideasole.com"
    rate_limit_per_minute: int = 20
    session_ttl_hours: int = 720
    memory_recent_messages: int = 15
    max_message_chars: int = 4000
    conversation_retention_days: int | None = None

    whatsapp_number: str = "917699753019"

    # Reserved for later milestones (kept configurable, never hard-coded).
    llm_provider: str = "nvidia_nim"
    llm_model: str = ""
    llm_base_url: str = "https://integrate.api.nvidia.com/v1"
    llm_api_key: str = ""

    # Embedding settings
    embedding_provider: str = "nvidia_nim"
    embedding_model: str = ""
    embedding_dimensions: int = 0
    embedding_base_url: str = "https://integrate.api.nvidia.com/v1"
    embedding_api_key: str = ""

    # RAG settings
    rag_top_k: int = 10
    rag_final_k: int = 5
    rag_chunk_size: int = 700
    rag_chunk_overlap: int = 100
    rag_min_evidence_policy: str = "conservative"  # conservative, moderate, permissive

    # Reranker settings
    reranker_provider: str = "none"
    reranker_model: str = ""

    @field_validator("conversation_retention_days", mode="before")
    @classmethod
    def _empty_to_none(cls, v):
        return None if v in ("", None) else v

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]

    @model_validator(mode="after")
    def _validate_production(self):
        if self.app_env == "production":
            if self.app_secret_key == "replace-me":
                raise ValueError("APP_SECRET_KEY must be set in production")
            if self.database_url.startswith("sqlite"):
                raise ValueError("DATABASE_URL must point to PostgreSQL in production")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
