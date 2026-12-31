"""Runtime configuration. Every value can be set through an environment variable or `.env`."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Stored in the schema as vector(384). Changing it means a migration and re-embedding everything.
EMBEDDING_DIMENSIONS = 384


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: Literal["development", "test", "production"] = "development"
    database_url: str = "postgresql://saferoute@127.0.0.1:55432/saferoute"
    # Set to 0 behind a transaction-mode pooler such as PgBouncer or Neon's pooled endpoint.
    database_statement_cache_size: int = 100
    cors_origins: str = "http://localhost:3000,http://localhost:3100"

    # Auth. A production start without a real secret must fail.
    auth_secret: SecretStr = SecretStr("dev-only-insecure-secret")
    auth_token_ttl_seconds: int = 7 * 24 * 3600

    # Providers. Comma-separated, tried in order. Providers without a key are left out.
    provider_order: str = "openai,anthropic,gemini,openrouter,local,mock-primary,mock-backup"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-6-luna"
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-5-5"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    openrouter_api_key: SecretStr | None = None
    # Comma-separated and tried in order. They become openrouter, openrouter-2 and so on.
    openrouter_models: str = "openai/gpt-6-luna,anthropic/claude-haiku-5.5"
    # Any OpenAI-compatible server, such as vLLM or Ollama. Enabled when both are set.
    local_base_url: str | None = None
    local_model: str | None = None
    # Off in production when real keys exist, so mock text is never mistaken for a real answer.
    mock_providers_enabled: bool = True

    # Watchdog and deadlines
    first_token_timeout_s: float = 10.0
    inter_token_timeout_s: float = 10.0
    request_deadline_s: float = 90.0
    # JSON: {"model-name": {"first_token_s": 45, "inter_token_s": 15}}
    model_timeouts: dict[str, dict[str, float]] = Field(default_factory=dict)

    # Circuit breaker
    breaker_failure_threshold: int = 5
    breaker_window_s: float = 60.0
    breaker_open_s: float = 30.0
    default_rate_limit_cooldown_s: float = 20.0

    # Rate buffer. JSON: {"openai": {"rpm": 500, "tpm": 200000}}
    rate_buffer_ratio: float = 0.85
    provider_limits: dict[str, dict[str, int]] = Field(default_factory=dict)

    # Embeddings: `fastembed` runs locally, `openai` needs a key, `hash` is for tests only.
    embedding_backend: Literal["fastembed", "openai", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # RAG
    max_upload_bytes: int = 10 * 1024 * 1024
    max_documents_per_user: int = 25
    chunk_target_tokens: int = 500
    chunk_overlap_tokens: int = 50
    retrieval_candidates: int = 20
    retrieval_top_k: int = 5
    rrf_k: int = 60

    # Agent limits
    agent_max_steps: int = 8
    agent_max_tokens: int = 60_000
    agent_max_cost_usd: float = 0.25
    agent_max_active_seconds: float = 180.0
    approval_ttl_seconds: int = 24 * 3600

    # Public-demo protection
    daily_spend_cap_usd: float = 2.0
    # The health page alone polls about 14 times a minute, and each simulated failure adds 6 calls.
    ip_requests_per_minute: int = 120
    ip_llm_requests_per_minute: int = 15
    # Only enable behind a proxy that overwrites X-Forwarded-For.
    trusted_proxy_hops: int = 0


@lru_cache
def get_settings() -> Settings:
    return Settings()
