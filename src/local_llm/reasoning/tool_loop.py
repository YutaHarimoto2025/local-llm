"""Tool-call loop detection with state-change awareness."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

from .models import Finding, ToolCall

_SAFE_BASH = re.compile(
    r"^\s*(cat|ls|grep|rg|head|tail|sed -n|wc|find|stat|file|nvidia-smi|"
    r"lms ps|git status|git diff|git log|pytest --collect-only|python -c)\b"
)
_MODIFYING_NAMES = ("write", "edit", "apply", "patch", "create", "delete", "remove",
                    "move", "rename", "install", "load", "unload", "commit", "launch")


@dataclass(frozen=True)
class ResolvedCall:
    turn: int
    token: int
    call: ToolCall
    arguments_hash: str
    result_hash: str | None


def normalize_arguments(arguments: dict[str, Any]) -> str:
    def normalize(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key).strip(): normalize(item) for key, item in sorted(value.items())}
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        if isinstance(value, str):
            return value.strip()
        return value

    return json.dumps(normalize(arguments), sort_keys=True, ensure_ascii=False)


def arguments_hash(arguments: dict[str, Any]) -> str:
    return hashlib.sha256(normalize_arguments(arguments).encode()).hexdigest()[:16]


def result_hash(result: str | None) -> str | None:
    if result is None:
        return None
    return hashlib.sha256(result.encode(errors="replace")).hexdigest()[:16]


def is_modifying(call: ToolCall) -> bool:
    name = call.name.lower()
    if any(marker in name for marker in _MODIFYING_NAMES):
        return True
    if name in ("bash", "shell", "run", "execute", "terminal"):
        command = str(call.arguments.get("command") or call.arguments.get("cmd") or "")
        return not bool(_SAFE_BASH.match(command))
    return False


def resolve_calls(
    turns: Sequence[Any],
    text: str,
    index_at,
    turn_chars: Sequence[tuple[int, int]],
    turn_tokens: Sequence[tuple[int, int]],
) -> list[ResolvedCall]:
    resolved: list[ResolvedCall] = []
    for turn_index, turn in enumerate(turns):
        char_start, char_end = turn_chars[turn_index]
        token_start, token_end = turn_tokens[turn_index]
        cursor = char_start
        for call in turn.tool_calls:
            token: int
            if call.after_text:
                found = text.find(call.after_text, cursor, char_end)
                if found < 0:
                    found = text.find(call.after_text, char_start, char_end)
                if found >= 0:
                    cursor = found + len(call.after_text)
                    token = index_at(cursor)
                else:
                    token = token_start
            elif call.at_token is not None:
                token = max(token_start, min(token_end, token_start + int(call.at_token)))
            else:
                token = token_end
            resolved.append(ResolvedCall(
                turn=turn_index,
                token=token,
                call=call,
                arguments_hash=arguments_hash(call.arguments),
                result_hash=result_hash(call.result),
            ))
    return resolved


def detect_tool_loops(calls: Sequence[ResolvedCall]) -> tuple[list[Finding], list[dict[str, Any]]]:
    findings: list[Finding] = []
    groups: dict[tuple[str, str], list[int]] = {}
    for position, resolved in enumerate(calls):
        groups.setdefault((resolved.call.name, resolved.arguments_hash), []).append(position)

    repeated: list[dict[str, Any]] = []
    for (name, digest), positions in groups.items():
        if len(positions) < 2:
            continue
        loop_positions: list[int] = []
        for previous, current in zip(positions, positions[1:]):
            between = calls[previous + 1:current]
            if any(is_modifying(item.call) for item in between):
                continue
            first, second = calls[previous], calls[current]
            if first.result_hash is None or second.result_hash is None:
                continue
            if first.result_hash != second.result_hash:
                continue
            loop_positions.append(current)
            start = first.token
            end = max(second.token, start + 1)
            findings.append(Finding(
                type="tool",
                start=start,
                end=end,
                confidence=0.8,
                reason=f"repeated {name} call returned the same result",
                related_start=first.token,
                related_end=max(first.token + 1, second.token),
                evidence={
                    "tool": name,
                    "arguments_hash": digest,
                    "result_hash": second.result_hash,
                    "reasoning_tokens_before_call": second.token - first.token,
                    "new_information_detected": False,
                },
            ))
        repeated.append({
            "tool": name,
            "arguments_hash": digest,
            "count": len(positions),
            "redundant_count": len(loop_positions),
            "first_token": calls[positions[0]].token,
            "last_token": calls[positions[-1]].token,
            "results_identical": len({calls[item].result_hash for item in positions}) == 1,
        })
    return findings, repeated
