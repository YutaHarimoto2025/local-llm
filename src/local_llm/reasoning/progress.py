"""Rule-based reasoning progress signals."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .models import Sentence
from .text import content_tokens, novel_anchors

_PATTERNS: dict[str, re.Pattern[str]] = {
    "hypothesis": re.compile(
        r"\b(maybe|perhaps|possibly|might|could be|i (?:think|suspect|guess|believe)|"
        r"hypothesis|assum(?:e|ing|ption)|it is possible|likely|seems?)\b", re.I),
    "rejection": re.compile(
        r"\b(ruled out|reject(?:ed)?|not (?:the|a) (?:case|cause)|wrong|false|"
        r"does not|doesn't|no longer|contradicts|incorrect|that is not)\b", re.I),
    "plan": re.compile(
        r"\b(let me|i(?:'ll| will| need to| should| am going to| want to)|next,? (?:i|we)|"
        r"first,? (?:i|we)|step \d)\b[^.]*?\b(read|run|check|inspect|grep|execut|write|"
        r"edit|open|test|verify|look at|search|query|measure|compare)\b", re.I),
    "intent": re.compile(
        r"\b(the|this) (?:user|request|task|question|goal)\b|"
        r"\buser (?:wants|asked|requested|is asking|said)\b|\bthey want\b", re.I),
    "conclusion": re.compile(
        r"\b(i (?:have|now have) (?:enough|sufficient)|decision time|time to (?:decide|answer)|"
        r"final answer|in conclusion|to conclude|so the answer is|the answer is|"
        r"i(?:'m| am) confident|let me (?:now )?(?:answer|finalize)|that solves it|"
        r"this confirms (?:the|that))\b", re.I),
    "evidence": re.compile(
        r"\b(the (?:result|output|log|config|file|error|test) (?:shows|says|indicates|contains)|"
        r"i (?:found|confirmed|verified|checked)|according to|the test (?:passed|failed)|"
        r"error:|the value is|it is written)\b", re.I),
    "verification": re.compile(
        r"\b(verified|confirmed|passes|passed|checks out|matches|consistent|correct)\b", re.I),
    "decision": re.compile(
        r"\b(i(?:'ll| will) (?:use|go with|apply|set|choose|change|write|edit)|"
        r"the correct (?:value|setting|file) is|therefore,? (?:set|use|apply)|"
        r"i am going to (?:set|apply|change))\b", re.I),
}


def classify(text: str) -> frozenset[str]:
    labels = {name for name, pattern in _PATTERNS.items() if pattern.search(text)}
    return frozenset(labels)


@dataclass(frozen=True)
class Progress:
    positions: tuple[int, ...]
    events: int
    last_position: int | None
    sentence_index: dict[int, int]


def progress_positions(sentences: Sequence[Sentence], total_tokens: int) -> Progress:
    known: set[str] = set()
    positions: list[int] = []
    for sentence in sentences:
        novel = novel_anchors(sentence.anchors, frozenset(known))
        if novel or sentence.labels & {"evidence", "verification", "rejection", "decision"}:
            positions.append(sentence.start)
        known.update(sentence.anchors)
    return Progress(tuple(sorted(set(positions))), len(set(positions)),
                    positions[-1] if positions else None, {})


def repeated_claims(sentences: Sequence[Sentence], token_slices: Sequence[Sequence[str]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, ...], list[Sentence]] = {}
    for sentence, slice_ in zip(sentences, token_slices):
        key = tuple(sorted(set(content_tokens(slice_))))
        if len(key) >= 3:
            groups.setdefault(key, []).append(sentence)
    repeated: list[dict[str, object]] = []
    for key, group in groups.items():
        if len(group) >= 2:
            repeated.append({
                "claim": " ".join(key)[:160],
                "count": len(group),
                "first_token": group[0].start,
                "last_token": group[-1].end,
            })
    repeated.sort(key=lambda item: (-int(item["count"]), int(item["first_token"])))
    return repeated[:20]


def stall_windows(
    positions: Sequence[int],
    total_tokens: int,
    *,
    minimum_tokens: int = 150,
    tool_positions: Sequence[int] = (),
) -> list[dict[str, int]]:
    boundaries = sorted({0, *positions, *tool_positions, total_tokens})
    stalls: list[dict[str, int]] = []
    for left, right in zip(boundaries, boundaries[1:]):
        if right - left < minimum_tokens:
            continue
        if any(left <= tool < right for tool in tool_positions):
            continue
        stalls.append({"start": left, "end": right, "tokens": right - left})
    return stalls


def progress_ratio(sentences: Sequence[Sentence]) -> float:
    if not sentences:
        return 0.0
    progressed = sum(1 for sentence in sentences if sentence.labels & {"evidence", "verification", "rejection", "decision"})
    return progressed / len(sentences)


def label_counts(sentences: Sequence[Sentence]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for sentence in sentences:
        counts.update(sentence.labels)
    return counts
