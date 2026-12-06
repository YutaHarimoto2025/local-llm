from __future__ import annotations

from pathlib import Path

from local_llm.benchmark import _detector_config
from local_llm.reasoning.agent import INITIAL, prompt_for
from local_llm.reasoning.evaluation import evaluate
from local_llm.reasoning.live import SWEEP_SAMPLING, judge, load_cases
from local_llm.cli import build_parser

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "reasoning_efficiency"


def test_detector_config_loads_toml() -> None:
    config = _detector_config()
    assert config.claim_similarity == 0.70
    assert config.hypothesis_similarity == 0.75


def test_sampling_sweep_covers_spec_conditions() -> None:
    assert list(SWEEP_SAMPLING) == [
        "B0", "P1", "P2", "P3", "P4", "R1", "R2", "R3", "T1", "T2", "T3",
    ]


def test_cases_have_answers_or_expectations() -> None:
    cases = load_cases()
    assert len(cases) >= 8
    for case in cases:
        assert "answer" in case or "expect_all" in case or "expect_any" in case


def test_real_logs_are_partial_and_detected() -> None:
    metrics = evaluate(ROOT)["metrics"]
    assert metrics["partial_traces"] == 2
    assert metrics["recall"] >= 0.8


def test_agent_prompt_uses_absolute_sandbox() -> None:
    root = Path("/tmp/local-llm-agent-test/sandbox")
    prompt = prompt_for(root)
    assert str(root) in prompt
    assert "0.40/0.60" in prompt
    assert INITIAL.strip().endswith('"0.38/0.62"')


def test_judge_numeric_and_keywords() -> None:
    ok, _ = judge({"answer": 1494}, "The result is ANSWER: 1494")
    assert ok
    ok, _ = judge({"expect_all": ["configs/model.toml", "0.38/0.62"]},
                  "See configs/model.toml, ratio 0.38/0.62")
    assert ok
    ok, _ = judge({"expect_any": ["unknown", "cannot"]}, "UNKNOWN: the evidence is missing")
    assert ok


def test_cli_accepts_reasoning_suites_and_instructions() -> None:
    parser = build_parser()
    args = parser.parse_args([
        "benchmark", "--suite", "reasoning-efficiency", "--backend", "all",
        "--sweep", "instructions", "--instructions", "both",
    ])
    assert args.suite == "reasoning-efficiency"
    assert args.backend == "all"
    assert args.sweep == "instructions"
    assert args.instructions == "both"
