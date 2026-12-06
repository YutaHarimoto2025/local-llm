from __future__ import annotations

from local_llm.reasoning import analyze_reasoning


def test_paraphrase_with_unit_conversion_is_a_loop() -> None:
    report = analyze_reasoning(
        "The model allocation must shift by about 600 MiB.\n\n"
        "We need to move roughly 0.6 GiB of the model."
    )
    assert "semantic" in report.loop_types


def test_new_numeric_evidence_is_progress() -> None:
    report = analyze_reasoning(
        "The allocation must shift by about 600 MiB.\n\n"
        "The allocation must shift by about 900 MiB after the new reservation."
    )
    assert "semantic" not in report.loop_types


def test_new_binding_is_progress() -> None:
    report = analyze_reasoning(
        "Check x = 4: 4 * 6 = 24, which is less than 25.\n\n"
        "Check x = 6: 6 * 4 = 24, also less than 25."
    )
    assert "semantic" not in report.loop_types
