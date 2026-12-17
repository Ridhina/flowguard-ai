"""Small provider-agnostic LLM client interface and exceptions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Base exception for LLM client failures."""


class LLMConfigurationError(LLMError):
    """Raised when API key, model name, or provider configuration is missing/invalid."""


class LLMProviderError(LLMError):
    """Raised when the upstream LLM API fails (network, quota, auth, server error)."""


class LLMOutputError(LLMError):
    """Raised when the LLM returns empty, malformed, or schema-invalid output."""


class LLMClient(ABC):
    """Minimal swappable interface for structured LLM calls."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short identifier for the active provider, e.g. 'gemini'."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Model identifier configured for this client."""

    @abstractmethod
    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.1,
    ) -> T:
        """Invoke the model and return a parsed, schema-validated Pydantic object.

        Raises:
            LLMConfigurationError: Configuration or credentials missing/invalid.
            LLMProviderError: Upstream API call failed.
            LLMOutputError: Response was empty, invalid JSON, or failed Pydantic validation.
        """
