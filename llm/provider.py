from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class LLMResponse:
    text: str
    usage: dict[str, Any] | None
    raw: dict[str, Any] | None
    model: str
    effort: str


class LLMProvider(ABC):
    """Abstract interface for LLM providers."""

    @abstractmethod
    def generate(
        self,
        role_messages: Sequence[Mapping[str, str]] | str,
        model_name: str,
        reasoning_effort: str,
        tools_schema: dict[str, Any] | None = None,
        timeout_sec: int | None = None,
    ) -> LLMResponse:
        """Generate text response from LLM provider."""
