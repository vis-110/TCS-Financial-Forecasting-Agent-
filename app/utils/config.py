"""
Application configuration.

All settings are loaded from environment variables (or a .env file via
python-dotenv).  Pydantic Settings validates types at startup so misconfigured
deployments fail fast rather than at runtime.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration object.

    Precedence (highest → lowest):
      1. Environment variables
      2. .env file
      3. Default values defined here
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Application
    # ------------------------------------------------------------------
    APP_NAME: str = "TCS ForCost API"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "Financial cost forecasting API powered by LangChain + RAG"
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    DEBUG: bool = False

    # ------------------------------------------------------------------
    # Server
    # ------------------------------------------------------------------
    HOST: str = "0.0.0.0"
    PORT: int = Field(default=8000, ge=1, le=65535)

    # ------------------------------------------------------------------
    # API versioning
    # ------------------------------------------------------------------
    API_V1_PREFIX: str = "/api/v1"

    # ------------------------------------------------------------------
    # CORS
    # ------------------------------------------------------------------
    # Comma-separated list of allowed origins, e.g.
    # ALLOWED_ORIGINS="http://localhost:3000,https://app.example.com"
    ALLOWED_ORIGINS: list[AnyHttpUrl | str] = ["http://localhost:3000"]

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def parse_origins(cls, value: str | list) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    # ------------------------------------------------------------------
    # Database
    # ------------------------------------------------------------------
    DATABASE_URL: str = "mysql+aiomysql://root:password@localhost:3306/tcs_forcost"

    # ------------------------------------------------------------------
    # OpenAI (legacy — kept for reference)
    # ------------------------------------------------------------------
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    OPENAI_TEMPERATURE: float = Field(default=0.0, ge=0.0, le=2.0)

    # ------------------------------------------------------------------
    # Google Gemini
    # ------------------------------------------------------------------
    GOOGLE_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.0-flash"
    GEMINI_TEMPERATURE: float = Field(default=0.0, ge=0.0, le=2.0)

    # ------------------------------------------------------------------
    # FAISS / Vector store
    # ------------------------------------------------------------------
    FAISS_INDEX_PATH: str = "data/faiss_index"

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------
    DOCUMENTS_DIR: str = "documents/reports"
    MAX_UPLOAD_SIZE_MB: int = Field(default=20, ge=1)

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------
    # Set USE_FAKE_EMBEDDINGS=true in .env to skip OpenAI embedding calls
    # when loading the FAISS index (useful for development / demo mode).
    USE_FAKE_EMBEDDINGS: bool = False

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    LOG_FORMAT: Literal["json", "text"] = "json"

    # ------------------------------------------------------------------
    # Request tracing
    # ------------------------------------------------------------------
    REQUEST_TIMEOUT_SECONDS: int = Field(default=60, ge=1)

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"

    @property
    def is_development(self) -> bool:
        return self.ENVIRONMENT == "development"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance.

    Cached so the .env file is parsed only once.  Use
    ``get_settings.cache_clear()`` in tests to inject different values.
    """
    return Settings()
