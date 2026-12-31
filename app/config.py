"""All settings come from environment variables (or a local .env file).

Like Spring's application.properties + @ConfigurationProperties, but typed and validated at startup.
"""

import os
from functools import lru_cache

from pydantic import BaseModel, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.tools import McpServer


class ModelPrice(BaseModel):
    """US dollars per million tokens."""

    input: float
    output: float


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=os.environ.get("ENV_FILE", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    internal_token: SecretStr  # shared with Java; the app does not start without it
    openai_api_key: SecretStr | None = None
    fake_ai: bool = False  # canned answers instead of OpenAI and web search, for tests and demos

    router_model: str = "gpt-4o-mini"
    general_model: str = "gpt-4o-mini"
    knowledge_model: str = "gpt-4o-mini"
    planning_model: str = "gpt-4o-mini"
    coding_model: str = "gpt-4o-mini"
    research_model: str = "gpt-4o-mini"
    router_timeout_seconds: float = 15.0
    model_timeout_seconds: float = 60.0
    max_output_tokens: int = 1500  # per model call, limits the cost
    coding_max_output_tokens: int = 6000

    tavily_api_key: SecretStr | None = None  # web search; without it the research agent says it can't search
    research_allowed_domains: list[str] = []  # empty: all public websites
    mcp_servers: list[McpServer] = []  # tools of the planning agent

    # Limits for one message, whatever the agents want to do.
    max_model_calls_per_turn: int = 20
    max_tokens_per_turn: int = 80_000

    turn_timeout_seconds: float = 240.0  # Java waits a little longer than this
    checkpoint_db_url: SecretStr | None = None  # PostgreSQL; without it, unfinished tasks are kept in memory
    java_base_url: str = "http://localhost:8080"
    fake_java: bool = False  # canned passages instead of the user's documents
    log_level: str = "INFO"

    metrics_token: SecretStr | None = None  # Prometheus must send it; without it, /metrics is closed
    # Only for the cost estimate in the metrics. December 2026, see https://openai.com/api/pricing
    model_prices: dict[str, ModelPrice] = {"gpt-4o-mini": ModelPrice(input=0.15, output=0.60)}


@lru_cache
def get_settings() -> Settings:
    """Read settings once and reuse them (like a singleton @Bean)."""
    return Settings()
