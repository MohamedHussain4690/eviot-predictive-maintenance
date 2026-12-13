"""
Centralized application configuration loaded from environment variables and optional .env file.
"""
import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from pydantic import BaseModel

# Load root or backend .env if present (no-op in cloud environments where vars are injected)
_root_env = Path(__file__).resolve().parent.parent.parent / ".env"
_backend_env = Path(__file__).resolve().parent.parent / ".env"
if _root_env.exists():
    load_dotenv(_root_env)
elif _backend_env.exists():
    load_dotenv(_backend_env)


class Settings(BaseModel):
    """Runtime settings for the EVIoT Predictive Maintenance API."""

    app_title: str = os.getenv(
        "APP_TITLE",
        "EVIoT Predictive Maintenance & Equipment Failure Early-Warning Portal",
    )
    app_version: str = os.getenv("APP_VERSION", "1.0.0")
    database_url: str = os.getenv(
        "DATABASE_URL", "sqlite+aiosqlite:///./predictive_maint.db"
    )
    cors_origins: str = os.getenv("CORS_ORIGINS", "*")
    secret_key: str = os.getenv("SECRET_KEY", "change_me_in_production")

    @property
    def cors_origins_list(self) -> List[str]:
        raw = self.cors_origins.strip()
        if not raw or raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]


settings = Settings()
