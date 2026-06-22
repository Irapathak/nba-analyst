"""Centralized configuration loaded from environment / .env.

Every layer (data, training, eval, serving) imports `settings` from here so the
project has a single source of truth for paths, model names, and secrets.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = two levels up from this file (src/nba_analyst/config.py -> repo root).
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="NBA_ANALYST_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Data ---
    db_path: Path = Field(default=Path("data/nba.sqlite"))
    dataset_dir: Path = Field(default=Path("datasets"))

    # --- Model / inference ---
    base_model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    adapter_path: str = ""
    backend: str = "stub"  # hf | openai | stub
    max_new_tokens: int = 512
    temperature: float = 0.4

    # --- Serving ---
    api_keys: str = "dev-key-change-me"
    rate_limit: str = "30/minute"

    # --- Judge / OpenAI-compatible ---
    judge_model: str = "gpt-4o-mini"

    @property
    def db_abspath(self) -> Path:
        p = self.db_path
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def dataset_abspath(self) -> Path:
        p = self.dataset_dir
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
