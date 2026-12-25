"""All settings come from environment variables (or a local .env file).

Like Spring's application.properties + @ConfigurationProperties, but typed and validated at startup.
"""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    internal_token: SecretStr  # INTERNAL_TOKEN - required, app won't start without it
    openai_api_key: SecretStr | None = None  # OPENAI_API_KEY - without it, keyword routing is used
    router_model: str = "gpt-4o-mini"  # ROUTER_MODEL - small, cheap model is enough for routing
    router_timeout_seconds: float = 15.0  # ROUTER_TIMEOUT_SECONDS
    java_base_url: str = "http://localhost:8080"  # JAVA_BASE_URL
    log_level: str = "INFO"  # LOG_LEVEL


@lru_cache
def get_settings() -> Settings:
    """Read settings once and reuse them (like a singleton @Bean)."""
    return Settings()