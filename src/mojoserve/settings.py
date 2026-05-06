"""Environment-backed application settings."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MOJOSERVE_", env_file=".env")

    host: str = "127.0.0.1"
    port: int = 8000
    backend: str = "auto"
    max_batch_size: int = 8
    batch_timeout_ms: float = 2.0
    log_level: str = "info"
    enable_profiling: bool = False

