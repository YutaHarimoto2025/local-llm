"""Lexical repetition detectors: n-grams, duplicate runs, longest repeat."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .models import Finding
from .text import is_code_like

DEFAULT_NGRAMS = (3, 5, 8, 16)
DEFAULT_WINDOWS = (256, 512, 1024, 2048)
_BASE = 1_000_003
_MASK = (1 << 64) - 1


@dataclass(frozen=True)
class RepetitionStats:
    rates: dict[str, float]
    window_max: dict[int, float]
    window_last: dict[int, float]
    trend: float


def repetition_rate(tokens: Sequence[str], size: int) -> tuple[int, int, float]:
    if size <= 0:
        raise ValueError("size must be positive")
    total = max(0, len(tokens) - size + 1)
    if total == 0:
        return 0, 0, 0.0
    unique = len({tuple(tokens[index:index + size]) for index in range(total)})
    return total, unique, 1.0 - unique / total


def repetition_stats(
    tokens: Sequence[str],
    sizes: Iterable[int] = DEFAULT_NGRAMS,
    windows: Iterable[int] = DEFAULT_WINDOWS,
) -> RepetitionStats:
    rates = {f"{size}gram": repetition_rate(tokens, size)[2] for size in sizes}
    window_max: dict[int, float] = {}
    window_last: dict[int, float] = {}
    for window in windows:
        if len(tokens) < window:
            window_max[window] = repetition_rate(tokens, 8)[2] if len(tokens) >= 8 else 0.0
            window_last[window] = window_max[window]
            continue
        step = max(1, window // 2)
        values = [
            repetition_rate(tokens[start:start + window], 8)[2]
            for start in range(0, len(tokens) - window + 1, step)
        ]
        values.append(repetition_rate(tokens[-window:], 8)[2])
        window_max[window] = max(values)
        window_last[window] = values[-1]
    trend = 0.0
    if len(tokens) >= 64:
        middle = len(tokens) // 2
        trend = repetition_rate(tokens[middle:], 8)[2] - repetition_rate(tokens[:middle], 8)[2]
    return RepetitionStats(rates, window_max, window_last, trend)


def consecutive_repeats(tokens: Sequence[str], minimum: int = 5) -> list[Finding]:
    findings: list[Finding] = []
    start = 0
    for index in range(1, len(tokens) + 1):
        if index < len(tokens) and tokens[index] == tokens[start]:
            continue
        run = index - start
        if run >= minimum:
            findings.append(Finding(
                type="lexical",
                start=start,
                end=index,
                confidence=min(1.0, 0.6 + 0.05 * run),
                reason=f"same token repeated {run} times: {tokens[start]!r}",
                related_start=start,
                related_end=start + 1,
                evidence={"token": tokens[start], "run": run},
            ))
        start = index
    return findings


def duplicate_runs(tokens: Sequence[str], size: int = 16, min_length: int = 12) -> list[Finding]:
    """Find later occurrences of a repeated token run and expand them maximally."""
    if len(tokens) < size or size < min_length:
        return []
    findings: list[Finding] = []
    seen: dict[tuple[str, ...], int] = {}
    index = 0
    while index <= len(tokens) - size:
        gram = tuple(tokens[index:index + size])
        first = seen.get(gram)
        if first is None:
            seen[gram] = index
            index += 1
            continue
        back = 0
        while first - back - 1 >= 0 and index - back - 1 >= 0 and tokens[first - back - 1] == tokens[index - back - 1]:
            back += 1
        forward = size
        while index + forward < len(tokens) and tokens[first + forward] == tokens[index + forward]:
            forward += 1
        match_start = index - back
        match_end = index + forward
        if match_end - match_start >= min_length:
            findings.append(Finding(
                type="lexical",
                start=match_start,
                end=match_end,
                confidence=min(1.0, 0.55 + 0.01 * (match_end - match_start)),
                reason=f"{match_end - match_start} tokens repeated from earlier reasoning",
                related_start=first - back,
                related_end=first + forward,
                evidence={"length": match_end - match_start},
            ))
        index = max(index + 1, match_end)
    return findings


def longest_repeated_substring(tokens: Sequence[str], min_length: int = 12) -> dict[str, object] | None:
    if len(tokens) < min_length * 2:
        return None
    ids = _ids(tokens)
    low, high = min_length, len(tokens)
    best: tuple[int, int, int] | None = None
    while low <= high:
        length = (low + high) // 2
        pair = _find_repeat(ids, length)
        if pair is None:
            high = length - 1
        else:
            best = (length, pair[0], pair[1])
            low = length + 1
    if best is None:
        return None
    length, left, right = best
    return {"length": length, "start": left, "end": left + length, "related_start": right,
            "related_end": right + length}


def _ids(tokens: Sequence[str]) -> list[int]:
    table: dict[str, int] = {}
    return [table.setdefault(token, len(table) + 1) for token in tokens]


def _find_repeat(ids: Sequence[int], length: int) -> tuple[int, int] | None:
    if length <= 0 or length > len(ids):
        return None
    prefix = [0] * (len(ids) + 1)
    powers = [1] * (len(ids) + 1)
    for index, value in enumerate(ids):
        prefix[index + 1] = (prefix[index] * _BASE + value) & _MASK
        powers[index + 1] = (powers[index] * _BASE) & _MASK
    seen: dict[int, int] = {}
    for start in range(0, len(ids) - length + 1):
        digest = (prefix[start + length] - prefix[start] * powers[length]) & _MASK
        first = seen.get(digest)
        if first is not None and first != start:
            return start, first
        seen[digest] = start
    return None


def lexical_findings(tokens: Sequence[str], *, ngram_size: int = 16) -> list[Finding]:
    findings = duplicate_runs(tokens, size=ngram_size)
    findings.extend(consecutive_repeats(tokens))
    return _dedupe(findings)


def _dedupe(findings: Sequence[Finding]) -> list[Finding]:
    ordered = sorted(findings, key=lambda item: (item.start, item.end, item.type))
    result: list[Finding] = []
    for finding in ordered:
        if result and finding.start < result[-1].end and finding.type == result[-1].type:
            previous = result[-1]
            if finding.end > previous.end:
                result[-1] = Finding(
                    type=previous.type, start=previous.start, end=finding.end,
                    confidence=max(previous.confidence, finding.confidence),
                    reason=previous.reason, related_start=previous.related_start,
                    related_end=max(previous.related_end or 0, finding.related_end or 0),
                    evidence=dict(previous.evidence),
                )
            continue
        result.append(finding)
    return result


def sentence_is_loopable(text: str, minimum_tokens: int = 5) -> bool:
    return len(text.split()) >= minimum_tokens and not is_code_like(text)
