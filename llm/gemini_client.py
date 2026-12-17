"""Google Gemini API implementation of LLMClient using the official google-genai SDK."""

from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel, ValidationError

from llm.base import (
    LLMClient,
    LLMConfigurationError,
    LLMOutputError,
    LLMProviderError,
)

T = TypeVar("T", bound=BaseModel)


class GeminiLLMClient(LLMClient):
    """LLMClient backed by Google Gemini API (google-genai SDK)."""

    def __init__(self, *, api_key: str, model: str) -> None:
        if not api_key or not api_key.strip() or api_key.strip() == "your-gemini-api-key-here":
            raise LLMConfigurationError(
                "Missing LLM_API_KEY (or GEMINI_API_KEY). Add your Google AI Studio key to .env."
            )
        if not model or not model.strip():
            raise LLMConfigurationError("Missing LLM_MODEL in .env (e.g. gemini-3.8-flash).")

        try:
            from google import genai
        except ImportError as exc:
            raise LLMConfigurationError(
                "The 'google-genai' package is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self._api_key = api_key.strip()
        self._model = model.strip()
        self._client = genai.Client(api_key=self._api_key)

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.1,
    ) -> T:
        from google.genai import errors as genai_errors
        from google.genai import types

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=response_model,
                    temperature=temperature,
                ),
            )
        except genai_errors.APIError as exc:
            raise LLMProviderError(f"Gemini API error ({exc.code}): {exc.message}") from exc
        except Exception as exc:
            raise LLMProviderError(f"Failed to call Gemini API: {exc}") from exc

        raw_text = getattr(response, "text", None)
        if not raw_text or not raw_text.strip():
            raise LLMOutputError("Gemini returned an empty response body.")

        try:
            return response_model.model_validate_json(raw_text)
        except ValidationError as exc:
            raise LLMOutputError(
                f"Gemini output did not match schema {response_model.__name__}: {exc}"
            ) from exc
