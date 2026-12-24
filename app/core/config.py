# app/core/config.py
import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application Settings Configuration.
    Automatically maps validated environment configurations from a local .env file.
    """
    APP_NAME: str = "MedMemory AI Engine"
    API_V1_STR: str = "/api/v1"

    ENV: str = os.getenv("ENV", "development")
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", "postgresql://postgres:local_secret@localhost:5432/medmemory"
    )
    
    MEDMEMORY_QDRANT_HOST: str = os.getenv("MEDMEMORY_QDRANT_HOST", "localhost")
    MEDMEMORY_QDRANT_PORT: str = os.getenv("MEDMEMORY_QDRANT_PORT", "6333")
    MEDMEMORY_QDRANT_API_KEY: str = os.getenv("MEDMEMORY_QDRANT_API_KEY", "")
    OLLAMA_EMBED_MODEL: str = os.getenv("OLLAMA_EMBED_MODEL", "mxbai-embed-large:latest")

    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    MEDMEMORY_OLLAMA_MODEL: str = os.getenv("MEDMEMORY_OLLAMA_MODEL", "qwen2.5:3b")
    MEDMEMORY_LLM_TIMEOUT: float = os.getenv("MEDMEMORY_LLM_TIMEOUT", 60.0)
    
    JWT_SECRET_KEY: str = os.getenv("MEDMEMORY_JWT_SECRET", "super_secret_system_level_crypto_key_change_me_in_prod")
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440   # 24hrs expiry...

    OTP_EXPIRE_MINUTES: int = 10
    SMTP_HOST: str = os.getenv("SMTP_HOST", "smtp.gmail.com")
    SMTP_PORT: int = int(os.getenv("SMTP_PORT", "587"))
    SMTP_USERNAME: str = os.getenv("SMTP_USERNAME", "")
    SMTP_PASSWORD: str = os.getenv("SMTP_PASSWORD", "")
    SMTP_FROM_EMAIL: str = os.getenv(
        "SMTP_FROM_EMAIL", "MedMemory-AI <srinivasbatthula05.official@gmail.com>"
    )
    SMTP_USE_TLS: bool = os.getenv("SMTP_USE_TLS", "true").strip().lower() in {
        "true",
        "1",
        "yes",
        "on",
    }
    QUEUE_DRIVER: str = os.getenv("QUEUE_DRIVER", "inprocess")

    # Configures strict casing match and ignores extra internal system environment tokens
    model_config = SettingsConfigDict(
        env_file=".env", 
        case_sensitive=True,
        extra="ignore"  # Prevents extra_forbidden crashes for missing declarations
    )

settings = Settings()
