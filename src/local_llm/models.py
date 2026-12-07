"""Result and message types."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None

    @classmethod
    def from_api(cls, raw: dict[str, Any] | None) -> "Usage":
        raw = raw or {}
        details = raw.get("completion_tokens_details") or {}
        return cls(
            prompt_tokens=raw.get("prompt_tokens"),
            completion_tokens=raw.get("completion_tokens"),
            reasoning_tokens=details.get("reasoning_tokens"),
        )


@dataclass(frozen=True)
class AskResult:
    text: str
    reasoning: str
    model: str
    effort: str
    usage: Usage
    ttft_s: float | None
    total_s: float
    tokens_per_second: float | None
    finish_reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    first_answer_s: float | None = None

    @property
    def output_tokens(self) -> int | None:
        return self.usage.completion_tokens

    @property
    def reasoning_tokens(self) -> int | None:
        return self.usage.reasoning_tokens


@dataclass(frozen=True)
class StreamEvent:
    kind: str  # reasoning | text | done
    text: str = ""
    result: AskResult | None = None
