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


def test_quality_set_matches_declared_composition() -> None:
    from collections import Counter
    from local_llm.benchmark import QUALITY_QUICK_IDS, _load_cases

    cases = _load_cases("quality")
    assert len(cases) == 50
    assert Counter(case["domain"] for case in cases) == {
        "math": 12, "algorithms": 12, "coding": 10,
        "physics": 8, "probability": 5, "complexity": 3,
    }
    assert Counter(case["difficulty"] for case in cases) == {
        "easy": 5, "medium": 25, "hard": 20,
    }
    assert {case["split"] for case in cases} == {"final"}
    assert set(QUALITY_QUICK_IDS) <= {case["id"] for case in cases}


def test_quality_dev_set_is_separate() -> None:
    from local_llm.benchmark import _load_cases

    cases = _load_cases("quality-dev")
    assert len(cases) == 12
    assert {case["split"] for case in cases} == {"dev"}


def test_choice_grader_accepts_theta_variants() -> None:
    from local_llm.benchmark import _choice_ok

    assert _choice_ok({"answer": "Theta(n^2)"}, "Therefore ANSWER: Θ(n²)")[0]
    assert not _choice_ok({"answer": "Theta(n^2)"}, "ANSWER: Theta(n log n)")[0]


def test_quality_summary_breaks_down_domain_and_difficulty() -> None:
    from local_llm.benchmark import CaseResult, _summary

    rows = [
        CaseResult("quality", "a", "high", 0, True, True, 0.0, False, True, 1.0,
                   domain="math", difficulty="easy"),
        CaseResult("quality", "b", "high", 0, False, True, 0.0, False, True, 2.0,
                   domain="math", difficulty="hard"),
    ]
    summary = _summary(rows)["quality:high"]
    assert summary["by_domain"]["math"]["accuracy"] == 0.5
    assert summary["by_difficulty"]["easy"]["n"] == 1


def test_quality_set_matches_declared_composition() -> None:
    from collections import Counter
    from local_llm.benchmark import QUALITY_QUICK_IDS, _load_cases

    cases = _load_cases("quality")
    assert len(cases) == 50
    assert Counter(case["domain"] for case in cases) == {
        "math": 12, "algorithms": 12, "coding": 10,
        "physics": 8, "probability": 5, "complexity": 3,
    }
    assert Counter(case["difficulty"] for case in cases) == {
        "easy": 5, "medium": 25, "hard": 20,
    }
    assert {case["split"] for case in cases} == {"final"}
    assert set(QUALITY_QUICK_IDS) <= {case["id"] for case in cases}


def test_quality_dev_set_is_separate() -> None:
    from local_llm.benchmark import _load_cases

    cases = _load_cases("quality-dev")
    assert len(cases) == 12
    assert {case["split"] for case in cases} == {"dev"}


def test_choice_grader_accepts_theta_variants() -> None:
    from local_llm.benchmark import _choice_ok

    assert _choice_ok({"answer": "Theta(n^2)"}, "Therefore ANSWER: Θ(n²)")[0]
    assert not _choice_ok({"answer": "Theta(n^2)"}, "ANSWER: Theta(n log n)")[0]


def test_quality_summary_breaks_down_domain_and_difficulty() -> None:
    from local_llm.benchmark import CaseResult, _summary

    rows = [
        CaseResult("quality", "a", "high", 0, True, True, 0.0, False, True, 1.0,
                   domain="math", difficulty="easy"),
        CaseResult("quality", "b", "high", 0, False, True, 0.0, False, True, 2.0,
                   domain="math", difficulty="hard"),
    ]
    summary = _summary(rows)["quality:high"]
    assert summary["by_domain"]["math"]["accuracy"] == 0.5
    assert summary["by_difficulty"]["easy"]["n"] == 1


class _FakeClient:
    from types import SimpleNamespace

    backend = SimpleNamespace(name="fake")
    effort = "high"

    def __init__(self, text: str, reasoning: str = "") -> None:
        self._text = text
        self._reasoning = reasoning

    def ask(self, prompt, **kwargs):
        from local_llm.models import AskResult, Usage

        return AskResult(
            text=self._text, reasoning=self._reasoning, model="fake", effort="high",
            usage=Usage(prompt_tokens=10, completion_tokens=5, reasoning_tokens=7),
            ttft_s=None, total_s=0.5, tokens_per_second=10.0, finish_reason="stop",
        )


def test_judge_dispatches_numeric_choice_and_text() -> None:
    from local_llm.benchmark import _judge

    numeric = {"id": "n", "kind": "numeric", "answer": 6.0, "prompt": "q",
               "domain": "math", "difficulty": "easy", "split": "final"}
    result = _judge(_FakeClient("The value is ANSWER: 6"), numeric, "high", 0, "quality")
    assert result.ok and result.domain == "math" and result.reasoning_tokens == 7

    choice = {"id": "c", "kind": "choice", "answer": "Theta(n^2)", "prompt": "q"}
    assert _judge(_FakeClient("ANSWER: Θ(n²)"), choice, "high", 0, "quality").ok

    text = {"id": "t", "kind": "text", "expect_all": ["35"], "prompt": "q"}
    assert _judge(_FakeClient("35"), text, "high", 0, "quality").ok


def test_judge_records_timeout_without_aborting() -> None:
    from local_llm.benchmark import _judge

    class TimeoutClient(_FakeClient):
        def ask(self, prompt, **kwargs):
            raise TimeoutError("request timed out")

    case = {"id": "slow", "kind": "numeric", "answer": 1, "prompt": "q"}
    result = _judge(TimeoutClient(""), case, "high", 0, "quality")
    assert not result.ok and result.timed_out
