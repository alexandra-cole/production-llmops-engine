"""Typed settings and environment validation.

Every runtime knob is read from the environment (or a local .env file) and
validated once at startup. Secrets are held as ``SecretStr`` so they never
appear in logs, reprs, or the /health payload.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Service -----------------------------------------------------------
    app_name: str = "production-llmops-engine"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    # --- LLM ---------------------------------------------------------------
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(0.2, ge=0.0, le=2.0)
    agent_max_steps: int = Field(4, ge=1, le=8)

    # --- Redis semantic cache ----------------------------------------------
    redis_url: str = "redis://redis:6379/0"
    semantic_cache_threshold: float = Field(0.95, ge=0.5, le=1.0)
    cache_ttl_seconds: int = Field(86_400, gt=0)
    cache_index_name: str = "idx:semantic_cache"
    cache_key_prefix: str = "llmops:cache:"
    metrics_key: str = "llmops:metrics"
    hnsw_m: int = Field(16, ge=2, le=128)
    hnsw_ef_construction: int = Field(200, ge=10, le=2000)
    hnsw_ef_runtime: int = Field(10, ge=1, le=1000)

    # --- Embeddings --------------------------------------------------------
    embedding_provider: Literal["local", "openai"] = "local"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Observability (Langfuse) -----------------------------------------
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    # Optional: the id in your Langfuse URL (.../project/<id>/...). When set, trace
    # deep links are built locally instead of via an API lookup.
    langfuse_project_id: str | None = None

    # --- Ops ---------------------------------------------------------------
    admin_token: SecretStr | None = None  # enables DELETE /api/cache when set
    hit_latency_budget_ms: float = 25.0

    @field_validator("redis_url")
    @classmethod
    def _validate_redis_url(cls, v: str) -> str:
        if not re.match(r"^rediss?://", v):
            raise ValueError("REDIS_URL must start with redis:// or rediss://")
        return v

    @field_validator("langfuse_host")
    @classmethod
    def _strip_trailing_slash(cls, v: str) -> str:
        return v.rstrip("/")

    @property
    def max_cosine_distance(self) -> float:
        """RediSearch COSINE returns *distance* = 1 - cosine_similarity.

        A similarity threshold of 0.95 therefore means distance <= 0.05.
        """
        return round(1.0 - self.semantic_cache_threshold, 10)

    @property
    def llm_configured(self) -> bool:
        key = self.openai_api_key.get_secret_value() if self.openai_api_key else ""
        return bool(key) and not key.startswith("your_")

    @property
    def langfuse_configured(self) -> bool:
        pk = self.langfuse_public_key.get_secret_value() if self.langfuse_public_key else ""
        sk = self.langfuse_secret_key.get_secret_value() if self.langfuse_secret_key else ""
        return bool(pk and sk) and not pk.startswith("your_") and not sk.startswith("your_")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
