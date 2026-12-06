"""Canonical reasoning-policy prompts shared by the CLI, benchmark, and OpenCode plugin."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

REPO = Path(__file__).resolve().parents[2]
PROMPT_DIR = REPO / "configs" / "prompts"
POLICY_PATH = REPO / "configs" / "reasoning-policy.json"
MARKER = "<!-- local-llm:reasoning-policy -->"

PROMPT_FILES = {
    "anti_loop": PROMPT_DIR / "anti-loop.md",
    "japanese_output": PROMPT_DIR / "japanese-output.md",
}


@dataclass(frozen=True)
class InstructionSet:
    anti_loop: bool = False
    japanese_output: bool = False

    @property
    def names(self) -> tuple[str, ...]:
        names = []
        if self.anti_loop:
            names.append("anti_loop")
        if self.japanese_output:
            names.append("japanese_output")
        return tuple(names)

    @classmethod
    def parse(cls, value: str) -> "InstructionSet":
        if value == "none":
            return cls()
        if value == "anti-loop":
            return cls(anti_loop=True)
        if value == "japanese":
            return cls(japanese_output=True)
        if value == "both":
            return cls(anti_loop=True, japanese_output=True)
        raise ValueError(f"instructions must be none|anti-loop|japanese|both, got {value!r}")

    def text(self) -> str:
        parts = []
        if self.anti_loop:
            parts.append(_read(PROMPT_FILES["anti_loop"]))
        if self.japanese_output:
            parts.append(_read(PROMPT_FILES["japanese_output"]))
        return compose(parts)

    def suffix(self) -> str:
        text = self.text()
        return text


@dataclass(frozen=True)
class Policy:
    enabled: bool = False
    allowlist: tuple[tuple[str, str], ...] = ()
    instructions: InstructionSet = InstructionSet()
    debug: bool = False

    def allows(self, provider_id: str, model_id: str) -> bool:
        return (provider_id, model_id) in self.allowlist


def load_policy(path: Path | None = None) -> Policy:
    path = path or POLICY_PATH
    if not path.exists():
        return Policy()
    data = json.loads(path.read_text())
    allowlist = tuple(
        (str(item.get("providerID", "")), str(item.get("modelID", "")))
        for item in data.get("allowlist", [])
    )
    raw = data.get("instructions") or {}
    return Policy(
        enabled=bool(data.get("enabled", False)),
        allowlist=allowlist,
        instructions=InstructionSet(
            anti_loop=bool(raw.get("anti_loop", False)),
            japanese_output=bool(raw.get("japanese_output", False)),
        ),
        debug=bool(data.get("debug", False)),
    )


def should_apply(provider_id: str, model_id: str, policy: Policy | None = None) -> bool:
    policy = policy or load_policy()
    return policy.enabled and policy.allows(provider_id, model_id)


def compose(parts: Iterable[str]) -> str:
    body = "\n\n".join(part.strip() for part in parts if part.strip())
    if not body:
        return ""
    return f"{MARKER}\n{body}\n"


def append_once(system: str | None, suffix: str) -> str | None:
    """Append the policy suffix unless the marker is already present."""
    if not suffix or not suffix.strip():
        return system
    if system and MARKER in system:
        return system
    if not system:
        return suffix
    return f"{system.rstrip()}\n\n{suffix}"


def token_estimate(suffix: str) -> dict[str, int]:
    return {"chars": len(suffix), "words": len(suffix.split())}


def _read(path: Path) -> str:
    return path.read_text().strip()
