"""Shared pytest fixtures and MockLLMClient for FlowGuard AI tests."""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel

from llm.base import LLMClient

T = TypeVar("T", bound=BaseModel)


class MockLLMClient(LLMClient):
    """Deterministic mock LLM client returning pre-queued responses or raising queued errors."""

    def __init__(self, responses: list[Any], *, provider: str = "mock", model: str = "mock-model") -> None:
        self._responses = list(responses)
        self._provider = provider
        self._model = model
        self.calls: list[dict[str, Any]] = []

    @property
    def provider_name(self) -> str:
        return self._provider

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
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "response_model": response_model,
                "temperature": temperature,
            }
        )
        if not self._responses:
            raise AssertionError("MockLLMClient ran out of queued responses.")
        next_item = self._responses.pop(0)
        if isinstance(next_item, BaseException):
            raise next_item
        if isinstance(next_item, response_model):
            return next_item
        return response_model.model_validate(next_item)
