"""Application settings loaded from environment / .env."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AppSettings(BaseModel):
    """Runtime settings for FlowGuard AI Phase 1."""

    llm_provider: str = Field(default="gemini")
    llm_api_key: str = Field(default="")
    llm_model: str = Field(default="gemini-3.8-flash")
    runs_dir: Path = Field(default=PROJECT_ROOT / "data" / "runs")
    gold_dir: Path = Field(default=PROJECT_ROOT / "data" / "gold")

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "AppSettings":
        target_env = env_file or (PROJECT_ROOT / ".env")
        load_dotenv(dotenv_path=target_env, override=False)

        provider = os.getenv("LLM_PROVIDER", "gemini").strip() or "gemini"
        api_key = (
            os.getenv("LLM_API_KEY", "").strip()
            or os.getenv("GEMINI_API_KEY", "").strip()
        )
        model = os.getenv("LLM_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"

        return cls(
            llm_provider=provider,
            llm_api_key=api_key,
            llm_model=model,
        )
