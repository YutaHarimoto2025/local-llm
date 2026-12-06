from __future__ import annotations

from local_llm.instructions import (
    MARKER,
    InstructionSet,
    Policy,
    append_once,
    load_policy,
    should_apply,
    token_estimate,
)


def test_both_instructions_include_both_prompts_and_marker() -> None:
    suffix = InstructionSet.parse("both").suffix()
    assert MARKER in suffix
    assert "Reason efficiently" in suffix
    assert "回答は日本語" in suffix


def test_single_instruction_selection() -> None:
    anti = InstructionSet.parse("anti-loop").suffix()
    assert "Reason efficiently" in anti
    assert "回答は日本語" not in anti
    japanese = InstructionSet.parse("japanese").suffix()
    assert "回答は日本語" in japanese
    assert "Reason efficiently" not in japanese
    assert InstructionSet.parse("none").suffix() == ""


def test_append_once_is_idempotent() -> None:
    suffix = InstructionSet.parse("anti-loop").suffix()
    once = append_once("base", suffix)
    assert once and once.count(MARKER) == 1
    assert append_once(once, suffix) == once


def test_default_policy_is_disabled() -> None:
    policy = load_policy()
    assert policy.enabled is False
    assert ("lmstudio", "qwen4-35b-a3b") in policy.allowlist
    assert ("yasakani", "qwen4-35b-a3b") in policy.allowlist
    assert should_apply("lmstudio", "qwen4-35b-a3b") is False


def test_allowlist_scopes_provider_and_model() -> None:
    policy = Policy(enabled=True, allowlist=(("lmstudio", "qwen4-35b-a3b"),))
    assert should_apply("lmstudio", "qwen4-35b-a3b", policy)
    assert not should_apply("openai", "gpt-5", policy)
    assert not should_apply("lmstudio", "other", policy)


def test_token_estimate() -> None:
    estimate = token_estimate("one two three")
    assert estimate == {"chars": 13, "words": 3}
