"""Factory for creating the configured LLMClient from AppSettings."""

from __future__ import annotations

from core.config import AppSettings
from llm.base import LLMClient, LLMConfigurationError
from llm.gemini_client import GeminiLLMClient


def create_llm_client(settings: AppSettings) -> LLMClient:
    """Instantiate the configured LLM provider client."""
    provider = settings.llm_provider.strip().lower()
    if provider == "gemini":
        return GeminiLLMClient(api_key=settings.llm_api_key, model=settings.llm_model)

    raise LLMConfigurationError(
        f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Supported providers: gemini."
    )
