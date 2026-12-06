"""Sentence-level repetition detection without external embedding dependencies."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

from .models import Finding, Sentence
from .text import is_code_like, novel_anchors, semantic_terms, tokenize

_SYNONYMS = {
    "shift": "relocate", "shifts": "relocate", "shifted": "relocate", "shifting": "relocate",
    "move": "relocate", "moves": "relocate", "moved": "relocate", "moving": "relocate",
    "transfer": "relocate", "transferred": "relocate", "relocate": "relocate", "relocated": "relocate",
    "raise": "increase", "increase": "increase", "grow": "increase", "grown": "increase",
    "read": "check", "reads": "check", "reading": "check", "open": "check", "opened": "check",
    "lower": "decrease", "reduce": "decrease", "reduced": "decrease", "decrease": "decrease",
    "check": "check", "checks": "check", "checked": "check", "checking": "check",
    "inspect": "check", "inspected": "check", "verify": "check", "verified": "check",
    "calculate": "compute", "calculated": "compute", "calculation": "compute",
    "compute": "compute", "computed": "compute", "calculate": "compute",
    "setting": "config", "configuration": "config", "configs": "config",
}


_VERIFY_SENTENCE = re.compile(
    r"\b(check|verify|verified|test|confirm|confirmed|substitut|sanity|proof|yes|correct)\b",
    re.IGNORECASE,
)


def _canonical(token: str) -> str:
    token = _SYNONYMS.get(token, token)
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("ly"):
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


class SimilarityIndex:
    """TF-IDF cosine over canonical content terms, with an inverted index."""

    def __init__(self, texts: Sequence[str]) -> None:
        self.terms: list[Counter[str]] = []
        for text in texts:
            self.terms.append(Counter(_canonical(term) for term in semantic_terms(tokenize(text.lower()).tokens)))
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []
        self._postings: dict[str, list[int]] = {}
        total = len(texts)
        document_frequency: Counter[str] = Counter()
        for terms in self.terms:
            document_frequency.update(set(terms))
        for term, frequency in document_frequency.items():
            self._idf[term] = math.log((1 + total) / (1 + frequency)) + 1.0
        for index, terms in enumerate(self.terms):
            vector = {term: (1 + math.log(count)) * self._idf[term] for term, count in terms.items()}
            norm = math.sqrt(sum(value * value for value in vector.values()))
            self._vectors.append({term: value / norm for term, value in vector.items()} if norm else {})
            for term in terms:
                self._postings.setdefault(term, []).append(index)

    def score(self, left: int, right: int) -> float:
        a, b = self._vectors[left], self._vectors[right]
        if not a or not b:
            return 0.0
        cosine = 0.0
        if a and b:
            if len(a) > len(b):
                a, b = b, a
            cosine = sum(value * b.get(term, 0.0) for term, value in a.items())
        left_terms, right_terms = set(self.terms[left]), set(self.terms[right])
        union = left_terms | right_terms
        jaccard = len(left_terms & right_terms) / len(union) if union else 0.0
        return max(cosine, jaccard)

    def candidates(self, index: int, window: int = 200) -> list[int]:
        counts: Counter[int] = Counter()
        for term, frequency_list in self._postings.items():
            if len(frequency_list) > max(8, len(self.terms) // 3):
                continue
            position = _bisect(frequency_list, index)
            for previous in frequency_list[max(0, position - window):position]:
                counts[previous] += 1
        ranked = [item for item, count in counts.most_common(120) if count >= 2]
        if not ranked:
            ranked = list(range(max(0, index - 40), index))
        return ranked


def _bisect(values: Sequence[int], target: int) -> int:
    low, high = 0, len(values)
    while low < high:
        middle = (low + high) // 2
        if values[middle] < target:
            low = middle + 1
        else:
            high = middle
    return low


def sentence_findings(
    sentences: Sequence[Sentence],
    token_slices: Sequence[Sequence[str]],
    *,
    min_tokens: int = 6,
    high_similarity: float = 0.85,
    claim_similarity: float = 0.72,
    similarity: SimilarityIndex | None = None,
) -> list[Finding]:
    """Detect exact and paraphrased sentence repetition.

    A paraphrase is a loop only when it introduces no new anchor
    (number, size, path, identifier, quoted value).
    """
    index = similarity or SimilarityIndex([sentence.text for sentence in sentences])
    findings: list[Finding] = []
    exact_groups: dict[tuple[str, ...], list[int]] = {}
    known_anchors: set[str] = set()
    for position, sentence in enumerate(sentences):
        slice_ = token_slices[position]
        if len(slice_) < min_tokens or is_code_like(sentence.text):
            known_anchors.update(sentence.anchors)
            continue
        key = tuple(slice_)
        exact_groups.setdefault(key, []).append(position)
        novel = novel_anchors(sentence.anchors, frozenset(known_anchors))
        if not novel:
            for previous in index.candidates(position):
                earlier = sentences[previous]
                if len(token_slices[previous]) < min_tokens or is_code_like(earlier.text):
                    continue
                if _VERIFY_SENTENCE.search(sentence.text) or _VERIFY_SENTENCE.search(earlier.text):
                    continue
                score = index.score(position, previous)
                shared = bool(sentence.anchors) and not novel_anchors(sentence.anchors, earlier.anchors)
                if score >= high_similarity or (score >= claim_similarity and shared):
                    findings.append(Finding(
                        type="semantic",
                        start=sentence.start,
                        end=sentence.end,
                        confidence=round(score, 3),
                        reason=f"paraphrases earlier reasoning at token {earlier.start}",
                        related_start=earlier.start,
                        related_end=earlier.end,
                        evidence={"similarity": round(score, 3)},
                    ))
                    break
        known_anchors.update(sentence.anchors)
    for group in exact_groups.values():
        if len(group) < 2:
            continue
        first = sentences[group[0]]
        for position in group[1:]:
            sentence = sentences[position]
            findings.append(Finding(
                type="sentence",
                start=sentence.start,
                end=sentence.end,
                confidence=0.95,
                reason=f"same sentence as token {first.start}",
                related_start=first.start,
                related_end=first.end,
            ))
    return merge_parallel(findings)


def paragraph_findings(
    paragraphs: Sequence[tuple[int, int, str, int]],
    *,
    min_tokens: int = 10,
) -> list[Finding]:
    """Exact repeated paragraphs, reported separately from sentence loops."""
    seen: dict[str, tuple[int, int, int]] = {}
    findings: list[Finding] = []
    for start, end, text, turn in paragraphs:
        normalized = " ".join(text.lower().split())
        if len(normalized.split()) < min_tokens or is_code_like(text):
            continue
        first = seen.get(normalized)
        if first is None:
            seen[normalized] = (start, end, turn)
            continue
        findings.append(Finding(
            type="paragraph",
            start=start,
            end=end,
            confidence=0.95,
            reason=f"same paragraph as token {first[0]}",
            related_start=first[0],
            related_end=first[1],
        ))
    return findings


def merge_parallel(findings: Sequence[Finding], max_gap: int = 1, offset_slack: int = 2) -> list[Finding]:
    """Merge adjacent findings that describe the same shifted repetition."""
    ordered = sorted(findings, key=lambda item: (item.start, item.end))
    merged: list[Finding] = []
    for finding in ordered:
        if merged:
            previous = merged[-1]
            same_shift = (
                finding.related_start is not None
                and previous.related_start is not None
                and abs((finding.start - finding.related_start)
                        - (previous.start - previous.related_start)) <= offset_slack
            )
            if finding.type == previous.type and finding.start <= previous.end + max_gap and same_shift:
                merged[-1] = Finding(
                    type=previous.type,
                    start=previous.start,
                    end=max(previous.end, finding.end),
                    confidence=max(previous.confidence, finding.confidence),
                    reason=previous.reason,
                    related_start=previous.related_start,
                    related_end=max(previous.related_end or 0, finding.related_end or 0),
                    evidence=dict(previous.evidence),
                )
                continue
        merged.append(finding)
    return merged
