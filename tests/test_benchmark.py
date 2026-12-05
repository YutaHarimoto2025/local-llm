from __future__ import annotations

from local_llm.benchmark import _answer_ok, _extract_code, _repetition, _run_code


def test_answer_accepts_explicit_answer_token() -> None:
    ok, _ = _answer_ok({"answer": 60}, "The speed is **ANSWER: 60**")
    assert ok


def test_contradictory_answers_are_rejected() -> None:
    ok, detail = _answer_ok({"answer": 60}, "ANSWER: 60 ... correction ANSWER: 61")
    assert not ok
    assert "contradictory" in detail


def test_repetition_detects_loops() -> None:
    assert _repetition("word " * 100) > 0.9
    assert _repetition("one two three four five six seven eight nine ten") < 0.5


def test_extract_code_strips_fences() -> None:
    text = "Here:\n" + chr(96) * 3 + "python\ndef f():\n    return 1\n" + chr(96) * 3
    assert _extract_code(text, "f").startswith("def f")


def test_generated_code_runs_in_sandbox() -> None:
    ok, detail, sandbox = _run_code("def f():\n    return 42\n", "assert f() == 42")
    assert ok, detail
    assert sandbox in ("bwrap", "degraded")
