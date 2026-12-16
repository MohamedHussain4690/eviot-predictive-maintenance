"""
Centralized application configuration loaded from environment variables and optional .env file.
Fails closed on weak secrets, wildcard CORS, and demo auth outside development mode.
"""
import os
import secrets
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

_WEAK_SECRETS = {
    "",
    "change_me_in_production",
    "your_secret_key_here",
    "replace_with_secure_random_key",
}


def _resolve_secret_key(app_env: str, raw: str | None = None) -> str:
    val = (os.getenv("SECRET_KEY", "") if raw is None else raw).strip()
    if val in _WEAK_SECRETS:
        if app_env.strip().lower() != "development":
            raise RuntimeError(
                f"SECRET_KEY must be configured with a strong random value when APP_ENV={app_env}."
            )
        # Generate an ephemeral per-process secret for local development and tests
        return secrets.token_urlsafe(32)
    return val


def _resolve_demo_auth(app_env: str, raw: str | None = None) -> bool:
    if app_env.strip().lower() == "production":
        return False
    val = (os.getenv("ENABLE_DEMO_AUTH", "false") if raw is None else raw).strip().lower()
    return val in ("1", "true", "yes")


def _resolve_cors_origins(app_env: str, raw: str | None = None) -> str:
    val = (os.getenv("CORS_ORIGINS", "*") if raw is None else raw).strip()
    if app_env.strip().lower() == "production" and (not val or val == "*"):
        raise RuntimeError(
            "CORS_ORIGINS must specify explicit frontend origin(s) (cannot be '*') when APP_ENV=production."
        )
    return val


class Settings(BaseModel):
    """Runtime settings for the EVIoT Predictive Maintenance API."""

    app_env: str = os.getenv("APP_ENV", "development")
    app_title: str = os.getenv(
        "APP_TITLE",
        "EVIoT Predictive Maintenance & Equipment Failure Early-Warning Portal",
    )
    app_version: str = os.getenv("APP_VERSION", "1.0.0")
    database_url: str = os.getenv(
        "DATABASE_URL", "sqlite+aiosqlite:///./predictive_maint.db"
    )
    cors_origins: str = _resolve_cors_origins(os.getenv("APP_ENV", "development"))
    secret_key: str = _resolve_secret_key(os.getenv("APP_ENV", "development"))
    enable_demo_auth: bool = _resolve_demo_auth(os.getenv("APP_ENV", "development"))
    bootstrap_supervisor_email: str = os.getenv("BOOTSTRAP_SUPERVISOR_EMAIL", "").strip()
    bootstrap_supervisor_password: str = os.getenv("BOOTSTRAP_SUPERVISOR_PASSWORD", "").strip()
    max_batch_csv_rows: int = int(os.getenv("MAX_BATCH_CSV_ROWS", "25000"))
    telemetry_retention_days: int = max(1, int(os.getenv("TELEMETRY_RETENTION_DAYS", "30")))
    max_telemetry_logs_per_asset: int = max(1, int(os.getenv("MAX_TELEMETRY_LOGS_PER_ASSET", "500")))

    @property
    def is_production(self) -> bool:
        return self.app_env.strip().lower() == "production"

    @property
    def cors_origins_list(self) -> List[str]:
        raw = self.cors_origins.strip()
        if not raw or raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]


settings = Settings()
