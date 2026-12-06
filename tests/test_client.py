from __future__ import annotations

import pytest

from local_llm.client import LocalLLMClient
from local_llm.config import Settings
from local_llm.errors import UnsupportedFeature


def client() -> LocalLLMClient:
    return LocalLLMClient(settings=Settings(require_gpu_manager=False))


def body(effort: str) -> dict:
    return client()._build_body(
        "hello",
        effort=effort,
        system=None,
        history=None,
        images=None,
        max_tokens=None,
        temperature=None,
        response_format=None,
        stream=False,
    )


def test_default_effort_is_high() -> None:
    assert Settings().default_effort == "high"


def test_sampling_matches_qwen_recommendation() -> None:
    settings = Settings()
    high = settings.sampling("high")
    off = settings.sampling("off")
    assert (high["temperature"], high["top_p"], high["top_k"]) == (1.0, 0.95, 20)
    assert (off["temperature"], off["top_p"], off["top_k"], off["presence_penalty"]) == (0.7, 0.80, 20, 1.5)


def test_effort_maps_to_reasoning_effort() -> None:
    assert body("high")["reasoning_effort"] == "high"
    assert body("off")["reasoning_effort"] == "none"
    assert body("high")["temperature"] == 1.0
    assert body("off")["temperature"] == 0.7


def test_unsupported_effort_rejected() -> None:
    with pytest.raises(UnsupportedFeature):
        body("xhigh")


def test_system_suffix_is_sent_without_replacing_existing_system() -> None:
    from local_llm.instructions import InstructionSet, append_once

    system = append_once("base policy", InstructionSet.parse("anti-loop").suffix())
    assert system is not None and system.startswith("base policy")
    body = client()._build_body(
        "hello",
        effort="high",
        system=system,
        history=None,
        images=None,
        max_tokens=None,
        temperature=None,
        response_format=None,
        stream=False,
        sampling_overrides={"presence_penalty": 0.5, "repetition_penalty": 1.05},
    )
    assert body["messages"][0]["content"].startswith("base policy")
    assert "Reason efficiently" in body["messages"][0]["content"]
    assert body["presence_penalty"] == 0.5
    assert body["repetition_penalty"] == 1.05
    assert body["reasoning_effort"] == "high"
