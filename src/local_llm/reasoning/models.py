"""Data types shared by the reasoning-loop detectors."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

LOOP_TYPES = frozenset({
    "lexical",
    "sentence",
    "paragraph",
    "semantic",
    "calculation",
    "hypothesis",
    "planning",
    "intent",
    "tool",
    "termination",
    "cross_turn",
    "context",
})

SENTENCE_LABELS = frozenset({
    "hypothesis",
    "rejection",
    "plan",
    "intent",
    "conclusion",
    "evidence",
    "verification",
    "decision",
})


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation inside an agent trace."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    result: str | None = None
    after_text: str | None = None
    at_token: int | None = None
    duration_s: float | None = None
    ok: bool | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        return cls(
            name=str(data.get("name", "")),
            arguments=dict(data.get("arguments") or {}),
            result=data.get("result"),
            after_text=data.get("after_text"),
            at_token=data.get("at_token"),
            duration_s=data.get("duration_s"),
            ok=data.get("ok"),
        )


@dataclass(frozen=True)
class Turn:
    """One API turn. Reasoning text is what the model emitted before the answer."""

    reasoning: str = ""
    answer: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None
    elapsed_seconds: float | None = None
    compaction: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Turn":
        return cls(
            reasoning=str(data.get("reasoning") or ""),
            answer=str(data.get("answer") or ""),
            tool_calls=tuple(ToolCall.from_dict(item) for item in data.get("tool_calls") or []),
            finish_reason=data.get("finish_reason"),
            elapsed_seconds=data.get("elapsed_seconds"),
            compaction=bool(data.get("compaction", False)),
            metadata={k: v for k, v in data.items() if k not in _TURN_KEYS},
        )


_TURN_KEYS = {"reasoning", "answer", "tool_calls", "finish_reason", "elapsed_seconds", "compaction"}


@dataclass(frozen=True)
class Trace:
    """A single request or a multi-turn agent session."""

    trace_id: str = "trace"
    backend: str | None = None
    model: str | None = None
    effort: str | None = None
    turns: tuple[Turn, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trace":
        turns = data.get("turns")
        if turns is None:
            turns = [{
                "reasoning": data.get("reasoning", ""),
                "answer": data.get("answer", ""),
                "tool_calls": data.get("tool_calls") or [],
                "finish_reason": data.get("finish_reason"),
                "elapsed_seconds": data.get("elapsed_seconds"),
                "compaction": data.get("compaction", False),
            }]
        return cls(
            trace_id=str(data.get("trace_id", "trace")),
            backend=data.get("backend"),
            model=data.get("model"),
            effort=data.get("effort"),
            turns=tuple(Turn.from_dict(item) for item in turns),
            metadata={k: v for k, v in data.items() if k not in _TRACE_KEYS},
        )


_TRACE_KEYS = {"trace_id", "backend", "model", "effort", "turns", "reasoning", "answer",
               "tool_calls", "finish_reason", "elapsed_seconds", "compaction"}


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int
    end: int
    turn: int
    labels: frozenset[str] = frozenset()
    anchors: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Finding:
    type: str
    start: int
    end: int
    confidence: float
    reason: str
    related_start: int | None = None
    related_end: int | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def with_type(self, loop_type: str) -> "Finding":
        return Finding(
            type=loop_type,
            start=self.start,
            end=self.end,
            confidence=self.confidence,
            reason=self.reason,
            related_start=self.related_start,
            related_end=self.related_end,
            evidence=dict(self.evidence),
        )


@dataclass
class Report:
    """Detector output. None means unmeasured; it is never coerced to zero."""

    backend: str | None = None
    model: str | None = None
    effort: str | None = None
    trace_id: str | None = None
    reasoning_tokens: int | None = None
    answer_tokens: int | None = None
    elapsed_seconds: float | None = None
    loop_detected: bool | None = None
    loop_score: float | None = None
    loop_types: list[str] = field(default_factory=list)
    loop_onset_token: int | None = None
    tokens_after_loop_onset: int | None = None
    estimated_redundant_tokens: int | None = None
    estimated_redundant_token_ratio: float | None = None
    lexical_repetition: dict[str, float | None] = field(default_factory=dict)
    window_repetition: dict[str, dict[str, float]] = field(default_factory=dict)
    unique_token_ratio: float | None = None
    repetition_trend: float | None = None
    longest_repeat: dict[str, Any] | None = None
    semantic_evaluator: str = "tfidf-word"
    semantic_repetition_rate: float | None = None
    semantic_novelty: float | None = None
    repeated_claims: list[dict[str, Any]] = field(default_factory=list)
    repeated_calculations: list[dict[str, Any]] = field(default_factory=list)
    repeated_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    termination_attempts: int | None = None
    task_success: bool | None = None
    finish_reason: str | None = None
    tokenizer: str = "word"
    total_tokens: int = 0
    progress_events: int | None = None
    tokens_since_last_progress: int | None = None
    stalls: list[dict[str, Any]] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    turn_metrics: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
