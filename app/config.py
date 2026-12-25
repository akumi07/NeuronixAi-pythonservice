"""All settings come from environment variables (or a local .env file).

Like Spring's application.properties + @ConfigurationProperties, but typed and validated at startup.
"""

from functools import lru_cache

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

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

    turn_timeout_seconds: float = 240.0  # Java waits a little longer than this
    java_base_url: str = "http://localhost:8080"
    fake_java: bool = False  # canned passages instead of the user's documents
    log_level: str = "INFO"

    @field_validator("openai_api_key", mode="before")
    @classmethod
    def blank_is_missing(cls, value):
        return value or None


@lru_cache
def get_settings() -> Settings:
    """Read settings once and reuse them (like a singleton @Bean)."""
    return Settings()
