"""Deterministic text utilities for loop detection (standard library only)."""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"\w+(?:['\u2019]\w+)*|[^\w\s]", re.UNICODE)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])(?:[ \t]+|\n+)|\n+")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")

STOPWORDS = frozenset("""
a an the and or but if then than that this these those is are was were be been being
to of in on at by for from with without into over under about as it its it's we you
i he she they them their our your my me us do does did done have has had not no
so just very really quite also again more most much many some any all each
can could should would may might must will shall need needs needed want wants wanted
""".split())

_APPROX = frozenset({"approximately", "approx", "about", "around", "roughly", "nearly"})
_META = frozenset({"hypothesis", "hypotheses", "possibility", "possibilities", "maybe",
                   "perhaps", "possibly", "actually", "reconsider", "think", "thought"})
_UNITS = {
    "b": 1, "byte": 1, "bytes": 1,
    "kb": 1000, "mb": 1000 ** 2, "gb": 1000 ** 3, "tb": 1000 ** 4,
    "kib": 1024, "mib": 1024 ** 2, "gib": 1024 ** 3, "tib": 1024 ** 4,
    "kibibyte": 1024, "mebibyte": 1024 ** 2, "gibibyte": 1024 ** 3, "tebibyte": 1024 ** 4,
}

_SIZE_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>tib|gib|mib|kib|tb|gb|mb|kb|tebibyte|gibibyte|mebibyte|kibibyte|bytes?|b)\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_PATH_RE = re.compile(r"\b[\w.-]*\w+\.(?:py|toml|json|md|ya?ml|txt|cfg|ini|sh|log)\b")
_QUOTED_RE = re.compile(r"`([^`\n]+)`|\"([^\"\n]+)\"|'([^'\n]+)'")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\d[A-Za-z0-9_]*\b|\b[A-Za-z_]+_[A-Za-z0-9_]+\b")
_BIND_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(-?\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class Tokenized:
    text: str
    raw: tuple[str, ...]
    tokens: tuple[str, ...]
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    def index_at(self, char: int) -> int:
        return bisect.bisect_left(self.starts, char)


def tokenize(text: str) -> Tokenized:
    raw = [match.group(0) for match in _TOKEN_RE.finditer(text)]
    return Tokenized(
        text=text,
        raw=tuple(raw),
        tokens=tuple(item.lower() for item in raw),
        starts=tuple(match.start() for match in _TOKEN_RE.finditer(text)),
        ends=tuple(match.end() for match in _TOKEN_RE.finditer(text)),
    )


def sentence_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for match in _SENTENCE_BREAK.finditer(text):
        _append_span(spans, text, cursor, match.start())
        cursor = match.end()
    _append_span(spans, text, cursor, len(text))
    return spans


def paragraph_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for match in _PARAGRAPH_BREAK.finditer(text):
        _append_span(spans, text, cursor, match.start(), minimum=20)
        cursor = match.end()
    _append_span(spans, text, cursor, len(text), minimum=20)
    return spans


def _append_span(spans, text: str, start: int, end: int, minimum: int = 1) -> None:
    raw = text[start:end]
    stripped = raw.strip()
    if len(stripped) < minimum:
        return
    offset = start + len(raw) - len(raw.lstrip())
    spans.append((offset, offset + len(stripped), stripped))


def content_tokens(items) -> list[str]:
    return [
        token for token in items
        if token not in STOPWORDS and not token.isdigit() and any(ch.isalnum() for ch in token)
    ]


def semantic_terms(items) -> list[str]:
    terms: list[str] = []
    for token in items:
        if token in _APPROX:
            terms.append("<approx>")
            continue
        if token in STOPWORDS or token in _META or not any(ch.isalnum() for ch in token):
            continue
        if _NUMBER_RE.fullmatch(token):
            terms.append("<num>")
        elif token in _UNITS:
            terms.append("<size>")
        elif len(token) > 1:
            terms.append(token)
    return terms


def anchors(text: str) -> frozenset[str]:
    found: set[str] = set()
    size_spans: list[tuple[int, int]] = []
    for match in _SIZE_RE.finditer(text):
        number = float(match.group("num"))
        unit = _UNITS.get(match.group("unit").lower())
        if unit:
            found.add(f"size:{int(number * unit)}")
            size_spans.append(match.span())
    for match in _NUMBER_RE.finditer(text):
        if any(start <= match.start() < end for start, end in size_spans):
            continue
        value = abs(float(match.group(0)))
        found.add(f"num:{value:.6g}")
    for match in _PATH_RE.finditer(text):
        found.add(f"path:{match.group(0)}")
    for match in _QUOTED_RE.finditer(text):
        value = next(group for group in match.groups() if group is not None)
        if value.strip():
            found.add(f"str:{value.strip()}")
    for match in _IDENT_RE.finditer(text):
        found.add(f"id:{match.group(0)}")
    for match in _BIND_RE.finditer(text):
        found.add(f"bind:{match.group(1)}={match.group(2)}")
    return frozenset(found)


def novel_anchors(candidate: frozenset[str], known: frozenset[str]) -> frozenset[str]:
    """Anchors in candidate that are not already present in known (size-tolerant)."""
    known_sizes = [_anchor_value(item) for item in known if item.startswith("size:")]
    known_numbers = [_anchor_value(item) for item in known if item.startswith("num:")]
    novel: set[str] = set()
    for item in candidate:
        kind, _, raw = item.partition(":")
        value = _anchor_value(item)
        if kind == "size" and any(_close(value, other, 0.05) for other in known_sizes):
            continue
        if kind == "num" and any(_close(value, other, 0.001) for other in known_numbers):
            continue
        if item not in known:
            novel.add(item)
    return frozenset(novel)


def _anchor_value(item: str) -> float:
    try:
        return float(item.partition(":")[2])
    except ValueError:
        return 0.0


def _close(a: float, b: float, tolerance: float) -> bool:
    if a == b:
        return True
    return abs(a - b) <= tolerance * max(abs(a), abs(b), 1.0)


def jaccard(left, right) -> float:
    a, b = set(left), set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def is_code_like(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    code_marks = sum(stripped.count(mark) for mark in "{}[]();=")
    return code_marks >= max(3, len(stripped) // 20) or stripped.startswith("$ ")
