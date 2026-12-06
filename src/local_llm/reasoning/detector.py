"""Offline reasoning-loop detector and report builder."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from . import lexical
from .models import Finding, Report, Sentence, Trace, Turn
from .progress import classify, progress_positions, repeated_claims, stall_windows
from .semantic import SimilarityIndex, merge_parallel, paragraph_findings, sentence_findings
from .text import Tokenized, anchors, novel_anchors, paragraph_spans, sentence_spans, tokenize
from .tool_loop import ResolvedCall, detect_tool_loops, resolve_calls

_CALC = re.compile(
    r"(?P<a>-?\d+(?:\.\d+)?)\s*(?P<op>[-+*/])\s*(?P<b>-?\d+(?:\.\d+)?)"
    r"\s*=\s*(?P<c>-?\d+(?:\.\d+)?)"
)
_CALC_ARGS = re.compile(r"(?P<a>-?\d+(?:\.\d+)?)\s*(?P<op>[-+*/])\s*(?P<b>-?\d+(?:\.\d+)?)")
_CALC_RESULT = re.compile(r"=\s*(?P<c>-?\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class DetectorConfig:
    ngram_sizes: tuple[int, ...] = lexical.DEFAULT_NGRAMS
    windows: tuple[int, ...] = lexical.DEFAULT_WINDOWS
    min_sentence_tokens: int = 6
    sentence_similarity: float = 0.85
    claim_similarity: float = 0.70
    min_paragraph_tokens: int = 10
    min_loop_confidence: float = 0.5
    min_loop_tokens: int = 4
    termination_min_after: int = 30
    stall_tokens: int = 150
    plan_similarity: float = 0.7
    intent_similarity: float = 0.8
    hypothesis_similarity: float = 0.75


@dataclass
class PreparedTrace:
    trace: Trace
    text: str
    tokens: Tokenized
    turn_chars: list[tuple[int, int]]
    turn_tokens: list[tuple[int, int]]
    calls: list[ResolvedCall]
    sentences: list[Sentence]
    slices: list[tuple[str, ...]]
    paragraphs: list[tuple[int, int, str, int]]


def prepare_trace(trace: Trace) -> PreparedTrace:
    parts: list[str] = []
    turn_chars: list[tuple[int, int]] = []
    cursor = 0
    for index, turn in enumerate(trace.turns):
        if index:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(turn.reasoning)
        cursor += len(turn.reasoning)
        turn_chars.append((start, cursor))
    text = "".join(parts)
    tokens = tokenize(text)
    turn_tokens = [
        (tokens.index_at(start), tokens.index_at(end))
        for start, end in turn_chars
    ]
    calls = resolve_calls(trace.turns, text, tokens.index_at, turn_chars, turn_tokens)
    sentences: list[Sentence] = []
    slices: list[tuple[str, ...]] = []
    paragraphs: list[tuple[int, int, str, int]] = []
    for turn_index, turn in enumerate(trace.turns):
        offset = turn_chars[turn_index][0]
        for start, end, sentence_text in sentence_spans(turn.reasoning):
            token_start = tokens.index_at(offset + start)
            token_end = tokens.index_at(offset + end)
            if token_end <= token_start:
                continue
            sentences.append(Sentence(
                text=sentence_text,
                start=token_start,
                end=token_end,
                turn=turn_index,
                labels=classify(sentence_text),
                anchors=anchors(sentence_text),
            ))
            slices.append(tokens.tokens[token_start:token_end])
        for start, end, paragraph_text in paragraph_spans(turn.reasoning):
            paragraphs.append((
                tokens.index_at(offset + start),
                tokens.index_at(offset + end),
                paragraph_text,
                turn_index,
            ))
    return PreparedTrace(trace, text, tokens, turn_chars, turn_tokens, calls, sentences, slices, paragraphs)


def analyze_trace(trace: Trace | dict[str, Any], config: DetectorConfig | None = None) -> Report:
    if isinstance(trace, dict):
        trace = Trace.from_dict(trace)
    return _analyze(prepare_trace(trace), config or DetectorConfig())


def analyze_reasoning(
    reasoning: str,
    *,
    answer: str = "",
    trace_id: str = "trace",
    backend: str | None = None,
    model: str | None = None,
    effort: str | None = None,
    finish_reason: str | None = None,
    config: DetectorConfig | None = None,
) -> Report:
    trace = Trace(
        trace_id=trace_id,
        backend=backend,
        model=model,
        effort=effort,
        turns=(Turn(reasoning=reasoning, answer=answer, finish_reason=finish_reason),),
    )
    return analyze_trace(trace, config)


def _analyze(prepared: PreparedTrace, config: DetectorConfig) -> Report:
    trace = prepared.trace
    tokens = prepared.tokens.tokens
    sentences = prepared.sentences
    slices = prepared.slices
    findings: list[Finding] = []

    stats = lexical.repetition_stats(tokens, config.ngram_sizes, config.windows)
    findings.extend(lexical.lexical_findings(tokens))
    similarity = SimilarityIndex([sentence.text for sentence in sentences])
    findings.extend(sentence_findings(
        sentences, slices,
        min_tokens=config.min_sentence_tokens,
        high_similarity=config.sentence_similarity,
        claim_similarity=config.claim_similarity,
        similarity=similarity,
    ))
    findings.extend(paragraph_findings(prepared.paragraphs, min_tokens=config.min_paragraph_tokens))

    calc_findings, calculations = _calculation_findings(prepared)
    findings.extend(calc_findings)
    findings.extend(_planning_findings(sentences, prepared.calls, similarity, config))
    findings.extend(_intent_findings(sentences, similarity, config))
    findings.extend(_hypothesis_findings(sentences, prepared.calls, similarity, config))
    tool_findings, repeated_tools = detect_tool_loops(prepared.calls)
    findings.extend(tool_findings)
    termination_attempts = sum(1 for sentence in sentences if "conclusion" in sentence.labels)
    finding = _termination_finding(sentences, prepared.calls, tokens, config)
    if finding is not None:
        findings.append(finding)

    findings = _dedupe(findings)
    findings.extend(_cross_turn_findings(findings, prepared, config))
    findings = _dedupe(findings)
    qualifying = [item for item in findings if _qualifies(item, config)]

    for finding in list(qualifying):
        if finding.type == "sentence":
            span = prepared.tokens
            text = span.text
            char_start = span.starts[finding.start]
            char_end = span.ends[finding.end - 1] if finding.end - 1 < len(span.ends) else len(text)
            snippet = text[char_start:char_end]
            if snippet.count(". ") >= 1 and finding.end - finding.start >= 30:
                qualifying.append(finding.with_type("paragraph"))

    progress = progress_positions(sentences, len(tokens))
    tool_positions = [call.token for call in prepared.calls]
    stalls = stall_windows(
        progress.positions, len(tokens),
        minimum_tokens=config.stall_tokens,
        tool_positions=tool_positions,
    )

    loop_types = sorted({item.type for item in qualifying})
    onset = min((item.start for item in qualifying), default=None)
    covered = _covered_tokens(qualifying)
    total = len(tokens)
    sentence_loop_count = sum(
        1 for sentence in sentences
        if any(item.start <= sentence.start < item.end and item.type in ("sentence", "paragraph", "semantic")
               for item in qualifying)
    )
    semantic_rate = sentence_loop_count / len(sentences) if sentences else 0.0
    claims = repeated_claims(sentences, slices)
    claim_total = max(1, len(sentences))
    novelty = max(0.0, 1.0 - sum(int(item["count"]) - 1 for item in claims) / claim_total)
    max_window = max(stats.window_last.values(), default=0.0)
    score = min(1.0, 0.45 * (len(covered) / total if total else 0.0)
                + 0.25 * semantic_rate
                + 0.20 * max_window
                + 0.10 * min(1.0, len(qualifying) / 10))

    reasoning_tokens = _metadata_sum(trace, "reasoning_tokens")
    answer_tokens = _metadata_sum(trace, "answer_tokens")
    elapsed = sum(turn.elapsed_seconds for turn in trace.turns if turn.elapsed_seconds is not None) or None
    finish_reason = next((turn.finish_reason for turn in reversed(trace.turns) if turn.finish_reason), None)

    report = Report(
        backend=trace.backend,
        model=trace.model,
        effort=trace.effort,
        trace_id=trace.trace_id,
        reasoning_tokens=reasoning_tokens,
        answer_tokens=answer_tokens,
        elapsed_seconds=round(elapsed, 3) if elapsed is not None else None,
        loop_detected=bool(qualifying),
        loop_score=round(score, 3),
        loop_types=loop_types,
        loop_onset_token=onset,
        tokens_after_loop_onset=(total - onset) if onset is not None else None,
        estimated_redundant_tokens=len(covered),
        estimated_redundant_token_ratio=round(len(covered) / total, 3) if total else 0.0,
        lexical_repetition={key: round(value, 4) for key, value in stats.rates.items()},
        window_repetition={
            str(size): {"max": round(stats.window_max[size], 4), "last": round(stats.window_last[size], 4)}
            for size in config.windows
        },
        unique_token_ratio=round(len(set(tokens)) / total, 4) if total else 0.0,
        repetition_trend=round(stats.trend, 4),
        longest_repeat=lexical.longest_repeated_substring(tokens, 12),
        semantic_repetition_rate=round(semantic_rate, 3),
        semantic_novelty=round(novelty, 3),
        repeated_claims=claims,
        repeated_calculations=calculations,
        repeated_tool_calls=repeated_tools,
        termination_attempts=termination_attempts,
        finish_reason=finish_reason,
        total_tokens=total,
        progress_events=progress.events,
        tokens_since_last_progress=(total - progress.last_position) if progress.last_position is not None else total,
        stalls=stalls,
        findings=qualifying,
        turn_metrics=_turn_metrics(prepared, qualifying),
    )
    task_success = trace.metadata.get("task_success")
    report.task_success = task_success if isinstance(task_success, bool) else None
    return report


def _turn_metrics(prepared: PreparedTrace, findings: Sequence[Finding]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, turn in enumerate(prepared.trace.turns):
        start, end = prepared.turn_tokens[index]
        rows.append({
            "turn": index,
            "reasoning_word_tokens": end - start,
            "answer_word_tokens": len(tokenize(turn.answer).tokens) if turn.answer else 0,
            "findings": sum(1 for item in findings if start <= item.start < end),
            "loop_types": sorted({item.type for item in findings if start <= item.start < end}),
            "elapsed_seconds": turn.elapsed_seconds,
            "compaction": turn.compaction,
            "reasoning_tokens": turn.metadata.get("reasoning_tokens"),
            "prompt_tokens": turn.metadata.get("prompt_tokens"),
        })
    return rows


def _metadata_sum(trace: Trace, key: str) -> int | None:
    values = [turn.metadata.get(key) for turn in trace.turns]
    present = [int(value) for value in values if isinstance(value, (int, float))]
    return sum(present) if present else None


def _qualifies(finding: Finding, config: DetectorConfig) -> bool:
    if finding.confidence < config.min_loop_confidence:
        return False
    minimum = 1 if finding.type == "tool" else config.min_loop_tokens
    return finding.end - finding.start >= minimum


def _dedupe(findings: Iterable[Finding]) -> list[Finding]:
    seen: set[tuple[Any, ...]] = set()
    result: list[Finding] = []
    for finding in sorted(findings, key=lambda item: (item.start, item.end, item.type)):
        key = (finding.type, finding.start, finding.end, finding.related_start)
        if key in seen:
            continue
        seen.add(key)
        result.append(finding)
    return result


def _covered_tokens(findings: Sequence[Finding]) -> set[int]:
    covered: set[int] = set()
    for finding in findings:
        covered.update(range(finding.start, finding.end))
    return covered


def _calculation_findings(prepared: PreparedTrace) -> tuple[list[Finding], list[dict[str, Any]]]:
    tokens = prepared.tokens
    seen: dict[tuple[str, str, str, str], tuple[int, int, str, int]] = {}
    findings: list[Finding] = []
    calculations: list[dict[str, Any]] = []
    for match in _CALC.finditer(tokens.text):
        a, op, b, c = (match.group(name) for name in ("a", "op", "b", "c"))
        key = _calc_key(a, op, b, c)
        start = tokens.index_at(match.start())
        end = max(start + 1, tokens.index_at(match.end()))
        expression = match.group(0)
        sentence = _sentence_at(prepared.sentences, start)
        entry = seen.get(key)
        if entry is None:
            seen[key] = (start, end, expression, sentence)
            continue
        if _verified_recheck(prepared.sentences[sentence].text if sentence >= 0 else ""):
            continue
        findings.append(Finding(
            type="calculation",
            start=start,
            end=end,
            confidence=0.9,
            reason=f"same calculation repeated: {expression}",
            related_start=entry[0],
            related_end=entry[1],
            evidence={"expression": expression},
        ))
        for record in calculations:
            if record["key"] == list(key):
                record["count"] += 1
                record["last_token"] = start
                break
        else:
            calculations.append({
                "expression": expression,
                "key": list(key),
                "count": 2,
                "first_token": entry[0],
                "last_token": start,
            })
    for sentence in prepared.sentences:
        args = _CALC_ARGS.findall(sentence.text)
        result = _CALC_RESULT.search(sentence.text)
        if not args or result is None:
            continue
        a, op, b = args[0]
        key = _calc_key(a, op, b, result.group("c"))
        entry = seen.get(key)
        if entry is None:
            seen[key] = (sentence.start, sentence.end, sentence.text, sentence.start)
            continue
        if sentence.start <= entry[0] < sentence.end:
            continue
        if _verified_recheck(sentence.text):
            continue
        if any(item.start < sentence.end and sentence.start < item.end for item in findings):
            continue
        findings.append(Finding(
            type="calculation",
            start=sentence.start,
            end=sentence.end,
            confidence=0.85,
            reason="same calculation inputs and result as earlier sentence",
            related_start=entry[0],
            related_end=entry[1],
        ))
    return merge_parallel(findings), calculations


def _sentence_at(sentences: Sequence[Sentence], token: int) -> int:
    for index, sentence in enumerate(sentences):
        if sentence.start <= token < sentence.end:
            return index
    return -1


_VERIFY = re.compile(
    r"\b(check|verify|verified|test|confirm|confirmed|substitut|independent|sanity|proof|yes|correct|works)\b",
    re.I,
)


def _verified_recheck(text: str) -> bool:
    return bool(_VERIFY.search(text))


def _calc_key(a: str, op: str, b: str, c: str) -> tuple[str, str, str, str]:
    left, right = float(a), float(b)
    if op in ("+", "*") and left > right:
        left, right = right, left
    return (f"{left:.6g}", op, f"{right:.6g}", f"{float(c):.6g}")


def _plans(sentences: Sequence[Sentence]) -> list[int]:
    return [index for index, sentence in enumerate(sentences) if "plan" in sentence.labels]


def _planning_findings(
    sentences: Sequence[Sentence],
    calls: Sequence[ResolvedCall],
    similarity: SimilarityIndex,
    config: DetectorConfig,
) -> list[Finding]:
    plans = _plans(sentences)
    tool_positions = [call.token for call in calls]
    findings: list[Finding] = []
    for position, current in enumerate(plans):
        sentence = sentences[current]
        next_start = sentences[plans[position + 1]].start if position + 1 < len(plans) else 10 ** 12
        if any(sentence.end <= token < next_start for token in tool_positions):
            continue
        for earlier_position in range(position - 1, -1, -1):
            earlier_index = plans[earlier_position]
            earlier = sentences[earlier_index]
            if any(earlier.end <= token < sentence.start for token in tool_positions):
                break
            score = similarity.score(current, earlier_index)
            if score >= config.plan_similarity:
                findings.append(Finding(
                    type="planning",
                    start=sentence.start,
                    end=sentence.end,
                    confidence=round(min(0.95, 0.55 + score / 2), 3),
                    reason="plan repeated without an intervening tool call",
                    related_start=earlier.start,
                    related_end=earlier.end,
                    evidence={"similarity": round(score, 3)},
                ))
                break
    return merge_parallel(findings)


def _intent_findings(
    sentences: Sequence[Sentence],
    similarity: SimilarityIndex,
    config: DetectorConfig,
) -> list[Finding]:
    intents = [index for index, sentence in enumerate(sentences) if "intent" in sentence.labels]
    findings: list[Finding] = []
    known: set[str] = set()
    for index, sentence in enumerate(sentences):
        if "intent" not in sentence.labels:
            known.update(sentence.anchors)
            continue
        if not novel_anchors(sentence.anchors, frozenset(known)):
            for previous in reversed(intents):
                if previous >= index:
                    continue
                score = similarity.score(index, previous)
                if score >= config.intent_similarity:
                    findings.append(Finding(
                        type="intent",
                        start=sentence.start,
                        end=sentence.end,
                        confidence=round(min(0.95, 0.5 + score / 2), 3),
                        reason="user intent re-interpreted without new information",
                        related_start=sentences[previous].start,
                        related_end=sentences[previous].end,
                        evidence={"similarity": round(score, 3)},
                    ))
                    break
        known.update(sentence.anchors)
    return merge_parallel(findings)


def _hypothesis_findings(
    sentences: Sequence[Sentence],
    calls: Sequence[ResolvedCall],
    similarity: SimilarityIndex,
    config: DetectorConfig,
) -> list[Finding]:
    hypotheses = [index for index, sentence in enumerate(sentences) if "hypothesis" in sentence.labels]
    findings: list[Finding] = []
    known: set[str] = set()
    for index, sentence in enumerate(sentences):
        if "hypothesis" not in sentence.labels:
            known.update(sentence.anchors)
            continue
        novel = novel_anchors(sentence.anchors, frozenset(known))
        if not novel:
            for previous in reversed(hypotheses):
                if previous >= index:
                    continue
                if any(sentences[previous].end <= call.token < sentence.start for call in calls):
                    break
                score = similarity.score(index, previous)
                if score >= config.hypothesis_similarity:
                    rejected = any(
                        "rejection" in sentences[item].labels
                        for item in range(previous + 1, index)
                    )
                    findings.append(Finding(
                        type="hypothesis",
                        start=sentence.start,
                        end=sentence.end,
                        confidence=round(min(0.95, 0.6 + score / 3), 3),
                        reason="hypothesis re-examined without new evidence"
                               + (" after rejection" if rejected else ""),
                        related_start=sentences[previous].start,
                        related_end=sentences[previous].end,
                        evidence={"similarity": round(score, 3), "rejected_between": rejected},
                    ))
                    break
        known.update(sentence.anchors)
    return merge_parallel(findings)


def _termination_finding(
    sentences: Sequence[Sentence],
    calls: Sequence[ResolvedCall],
    tokens: Sequence[str],
    config: DetectorConfig,
) -> Finding | None:
    conclusions = [index for index, sentence in enumerate(sentences) if "conclusion" in sentence.labels]
    if not conclusions:
        return None
    first = sentences[conclusions[0]]
    if any(call.token >= first.end for call in calls):
        return None
    if len(tokens) - first.end < config.termination_min_after:
        return None
    known = frozenset().union(*(sentence.anchors for sentence in sentences[:conclusions[0] + 1]))
    later = frozenset().union(*(sentence.anchors for sentence in sentences[conclusions[0] + 1:]))
    if novel_anchors(later, known):
        return None
    return Finding(
        type="termination",
        start=first.start,
        end=len(tokens),
        confidence=0.8,
        reason="reasoning continued after a stated conclusion without new evidence",
        evidence={"termination_attempts": len(conclusions),
                  "tokens_after_conclusion": len(tokens) - first.end},
    )


def _turn_of(token: int, prepared: PreparedTrace) -> int:
    for index, (start, end) in enumerate(prepared.turn_tokens):
        if start <= token < end:
            return index
    return len(prepared.turn_tokens) - 1


def _cross_turn_findings(
    findings: Sequence[Finding],
    prepared: PreparedTrace,
    config: DetectorConfig,
) -> list[Finding]:
    result: list[Finding] = []
    for finding in findings:
        if finding.related_start is None:
            continue
        current_turn = _turn_of(finding.start, prepared)
        related_turn = _turn_of(finding.related_start, prepared)
        if current_turn == related_turn:
            continue
        result.append(finding.with_type("cross_turn"))
        if any(turn.compaction for turn in prepared.trace.turns[related_turn + 1:current_turn + 1]):
            result.append(finding.with_type("context"))
    return result
