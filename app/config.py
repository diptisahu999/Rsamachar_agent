"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for the Rsamachar chatbot service."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    rsamachar_api_url: str = "https://test-admin.rsamachar.com/api/v1/py-articles-list"
    rsamachar_api_token: str = ""
    rsamachar_api_header_name: str = ""
    rsamachar_api_header_value: str = ""
    rsamachar_api_limit: int = 20
    rsamachar_api_offset: int = 0
    article_cache_ttl_seconds: int = 300
    request_timeout_seconds: float = 10.0
    sample_articles_path: Path = BASE_DIR / "data" / "sample_articles.json"

    enable_web_search: bool = True
    web_search_enabled: bool | None = None
    web_search_max_results: int = 4
    tavily_api_key: str = ""
    serper_api_key: str = ""

    # MySQL / MariaDB fallback database (Step 2)
    mysql_url: str = ""
    mysql_host: str = ""
    mysql_port: int = 3306
    mysql_user: str = ""
    mysql_password: str = ""
    mysql_database: str = ""
    mysql_articles_table: str = "articles"
    mysql_categories_table: str = "categories"
    mysql_base_article_url: str = "https://rsamachar.com"
    mysql_storage_base_url: str = ""
    mysql_status_filter: str = ""
    mysql_custom_query: str = ""
    db_latest_max_age_days: int = 7

    # Optional Laravel-style DB_* aliases
    db_connection: str = ""
    db_host: str = ""
    db_port: int | None = None
    db_database: str = ""
    db_username: str = ""
    db_password: str = ""

    @property
    def effective_mysql_host(self) -> str:
        return self.mysql_host.strip() or self.db_host.strip()

    @property
    def effective_mysql_port(self) -> int:
        if not self.mysql_host.strip() and self.db_port:
            return int(self.db_port)
        return int(self.mysql_port or 3306)

    @property
    def effective_mysql_user(self) -> str:
        return self.mysql_user.strip() or self.db_username.strip()

    @property
    def effective_mysql_password(self) -> str:
        return self.mysql_password or self.db_password

    @property
    def effective_mysql_database(self) -> str:
        return self.mysql_database.strip() or self.db_database.strip()

    @property
    def is_mysql_configured(self) -> bool:
        """Return True when MySQL URL or host+database+user credentials are set."""
        if self.mysql_url.strip():
            return True
        if (
            not self.mysql_host.strip()
            and self.db_connection.strip()
            and self.db_connection.strip().lower() not in {"mysql", "mariadb"}
        ):
            return False
        return bool(self.effective_mysql_host and self.effective_mysql_database and self.effective_mysql_user)

    @property
    def effective_web_search_enabled(self) -> bool:
        """Return whether Step 3 web search is enabled (WEB_SEARCH_ENABLED or ENABLE_WEB_SEARCH)."""
        if self.web_search_enabled is not None:
            return self.web_search_enabled
        return self.enable_web_search

    @property
    def is_serper_configured(self) -> bool:
        """Return True when a Serper.dev Google Search API key is configured."""
        return bool(self.serper_api_key.strip())

    @property
    def is_web_search_configured(self) -> bool:
        """Return True when Tavily or Serper web search API key is configured."""
        return bool(self.tavily_api_key.strip() or self.serper_api_key.strip())

    llm_provider: Literal["auto", "anthropic", "openai", "gemini", "none"] = "auto"
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_auth_token: str = ""
    anthropic_api_key: str = ""
    anthropic_model: str = "auto"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    @property
    def effective_anthropic_token(self) -> str:
        """Return whichever Anthropic token/key is configured."""
        return self.anthropic_auth_token.strip() or self.anthropic_api_key.strip()

    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "*"

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a list."""
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        return origins or ["*"]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
