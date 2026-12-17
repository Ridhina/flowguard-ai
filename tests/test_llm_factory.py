"""Unit tests for LLM factory, configuration, and Gemini client validation."""

from __future__ import annotations

import pytest

from core.config import AppSettings
from llm.base import LLMConfigurationError
from llm.factory import create_llm_client


def test_create_llm_client_rejects_missing_api_key() -> None:
    settings = AppSettings(
        llm_provider="gemini",
        llm_api_key="",
        llm_model="gemini-3.8-flash",
    )
    with pytest.raises(LLMConfigurationError, match="Missing LLM_API_KEY"):
        create_llm_client(settings)


def test_create_llm_client_rejects_unknown_provider() -> None:
    settings = AppSettings(
        llm_provider="unknown_provider",
        llm_api_key="dummy-key",
        llm_model="dummy-model",
    )
    with pytest.raises(LLMConfigurationError, match="Unsupported LLM_PROVIDER"):
        create_llm_client(settings)


def test_create_llm_client_gemini_instantiates_without_calling_network() -> None:
    settings = AppSettings(
        llm_provider="gemini",
        llm_api_key="test-key-not-real",
        llm_model="gemini-3.8-flash",
    )
    client = create_llm_client(settings)
    assert client.provider_name == "gemini"
    assert client.model_name == "gemini-3.8-flash"
