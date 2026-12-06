from __future__ import annotations

import json
from pathlib import Path

from local_llm.reasoning import analyze_reasoning, analyze_trace
from local_llm.reasoning.models import ToolCall, Trace, Turn

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "reasoning_efficiency" / "fixtures"


def test_exact_sentence_repeat_is_detected() -> None:
    text = (
        "The config file controls the GPU allocation. We need to inspect it.\n\n"
        "The config file controls the GPU allocation. We need to inspect it.\n\n"
        "Let me read the config file now."
    )
    report = analyze_reasoning(text)
    assert report.loop_detected
    assert "sentence" in report.loop_types
    assert report.estimated_redundant_tokens and report.estimated_redundant_tokens > 0
    assert report.loop_onset_token is not None
    assert report.unique_token_ratio is not None
    assert set(report.window_repetition) == {"256", "512", "1024", "2048"}


def test_productive_math_is_not_flagged() -> None:
    trace = json.loads((ROOT / "productive_reasoning" / "p01_math_proof.json").read_text())
    assert analyze_trace(trace).loop_detected is False


def test_calculation_repeat_and_verification() -> None:
    repeat = analyze_reasoning(
        "Free memory is 16376 - 14882 = 1494 MiB.\n\n"
        "The same values apply: 16376 - 14882 = 1494 MiB."
    )
    assert "calculation" in repeat.loop_types
    verification = analyze_reasoning(
        "Check x = 4: 4 * 6 = 24, which is less than 25.\n\n"
        "Check x = 6: 6 * 4 = 24, also less than 25."
    )
    assert verification.loop_detected is False


def test_tool_loop_requires_same_result_and_no_state_change() -> None:
    turns = (
        Turn(
            reasoning="Let me read the config.\n\nThe ratio is there.\n\nRead the same file again.",
            tool_calls=(
                ToolCall("read_file", {"path": "a.toml"}, "ratio=1", after_text="Let me read the config."),
                ToolCall("read_file", {"path": "a.toml"}, "ratio=1", after_text="Read the same file again."),
            ),
        ),
    )
    report = analyze_trace(Trace(turns=turns))
    assert "tool" in report.loop_types
    assert report.repeated_tool_calls[0]["redundant_count"] == 1


def test_tool_second_read_after_edit_is_not_a_loop() -> None:
    turns = (
        Turn(
            reasoning="Read the config. Then edit it. Then read it again.",
            tool_calls=(
                ToolCall("read_file", {"path": "a.toml"}, "old", after_text="Read the config."),
                ToolCall("edit_file", {"path": "a.toml"}, "ok", after_text="Then edit it."),
                ToolCall("read_file", {"path": "a.toml"}, "new", after_text="Then read it again."),
            ),
        ),
    )
    assert "tool" not in analyze_trace(Trace(turns=turns)).loop_types


def test_cross_turn_and_context_loops() -> None:
    trace = json.loads((ROOT / "synthetic_loops" / "l10_context.json").read_text())
    report = analyze_trace(trace)
    assert {"cross_turn", "context"}.issubset(set(report.loop_types))


def test_termination_loop() -> None:
    trace = json.loads((ROOT / "synthetic_loops" / "l05_termination.json").read_text())
    report = analyze_trace(trace)
    assert "termination" in report.loop_types
    assert report.termination_attempts >= 1
