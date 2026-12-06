"""Label-based evaluation of the offline detector."""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Iterable

from .detector import DetectorConfig, PreparedTrace, analyze_trace, prepare_trace
from .models import Finding, Trace

FIXTURE_ROOT = Path(__file__).resolve().parents[3] / "benchmarks" / "reasoning_efficiency"


def load_annotations(root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for path in sorted((root / "annotations").glob("*.json")):
        payload = json.loads(path.read_text())
        for item in payload:
            item["_source"] = path.name
            items.append(item)
    return items


def resolve_span(prepared: PreparedTrace, item: dict[str, Any]) -> tuple[int, int]:
    start_text = item["start_text"]
    occurrence = int(item.get("occurrence", 1))
    position = -1
    for _ in range(occurrence):
        position = prepared.text.find(start_text, position + 1)
        if position < 0:
            raise ValueError(f"start_text not found (occurrence {occurrence}): {start_text!r}")
    start_char = position
    if item.get("end_text"):
        end_position = prepared.text.find(item["end_text"], start_char)
        if end_position < 0:
            raise ValueError(f"end_text not found: {item['end_text']!r}")
        end_char = end_position + len(item["end_text"])
    else:
        end_char = start_char + len(start_text)
    start = prepared.tokens.index_at(start_char)
    end = max(start + 1, prepared.tokens.index_at(end_char))
    return start, end


def evaluate(root: Path | None = None, config: DetectorConfig | None = None) -> dict[str, Any]:
    root = root or FIXTURE_ROOT
    config = config or DetectorConfig()
    annotations = load_annotations(root)
    traces: list[dict[str, Any]] = []
    tp = fp = fn = 0
    normal_traces = 0
    normal_flagged = 0
    partial_traces = 0
    partial_candidates = 0
    latencies: list[int] = []
    ious: list[float] = []
    per_type: dict[str, dict[str, int]] = {}
    for item in annotations:
        fixture = root / "fixtures" / item["fixture"]
        trace = Trace.from_dict(json.loads(fixture.read_text()))
        prepared = prepare_trace(trace)
        report = analyze_trace(trace, config)
        expected = [
            {**loop, "span": resolve_span(prepared, loop), "matched": False}
            for loop in item.get("loops", [])
        ]
        row = {
            "fixture": item["fixture"],
            "trace_id": trace.trace_id,
            "normal": bool(item.get("normal")),
            "predicted_types": report.loop_types,
            "findings": [
                {"type": finding.type, "start": finding.start, "end": finding.end,
                 "confidence": finding.confidence}
                for finding in report.findings
            ],
            "expected": [
                {"types": entry["types"], "start": entry["span"][0], "end": entry["span"][1]}
                for entry in expected
            ],
            "matched": 0,
            "false_positives": 0,
        }
        if item.get("partial"):
            partial_traces += 1
        if item.get("normal"):
            normal_traces += 1
            if report.findings:
                normal_flagged += 1
            fp += len(report.findings)
            row["false_positives"] = len(report.findings)
            traces.append(row)
            continue
        for finding in report.findings:
            overlaps = [
                entry for entry in expected
                if _overlap(finding, entry["span"])
            ]
            if not overlaps:
                if item.get("partial"):
                    partial_candidates += 1
                    row["false_positives"] += 1
                    continue
                fp += 1
                row["false_positives"] += 1
                _type_count(per_type, finding.type, "fp")
                continue
            if any(finding.type in entry["types"] for entry in overlaps):
                for entry in overlaps:
                    if finding.type in entry["types"]:
                        entry["matched"] = True
                row["matched"] += 1
                _type_count(per_type, finding.type, "tp")
                span = _best_overlap(finding, overlaps)["span"]
                latencies.append(finding.start - span[0])
                ious.append(_iou(finding.start, finding.end, span[0], span[1]))
            # A different type on an annotated span is allowed (multi-label).
        for entry in expected:
            if entry["matched"]:
                tp += 1
            else:
                fn += 1
                for loop_type in entry["types"]:
                    _type_count(per_type, loop_type, "fn")
        traces.append(row)
    metrics = {
        "annotations": len(annotations),
        "loops_expected": tp + fn,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _f1(tp, fp, fn),
        "normal_traces": normal_traces,
        "normal_traces_flagged": normal_flagged,
        "false_positive_rate": _ratio(normal_flagged, normal_traces),
        "partial_traces": partial_traces,
        "partial_candidates": partial_candidates,
        "median_detection_latency_tokens": statistics.median(latencies) if latencies else None,
        "median_span_iou": round(statistics.median(ious), 3) if ious else None,
        "per_type": {
            name: {**counts, "precision": _ratio(counts["tp"], counts["tp"] + counts["fp"]),
                   "recall": _ratio(counts["tp"], counts["tp"] + counts["fn"])}
            for name, counts in sorted(per_type.items())
        },
    }
    return {"metrics": metrics, "traces": traces}


def _type_count(table: dict[str, dict[str, int]], name: str, key: str) -> None:
    entry = table.setdefault(name, {"tp": 0, "fp": 0, "fn": 0})
    entry[key] += 1


def _overlap(finding: Finding, span: tuple[int, int]) -> bool:
    return finding.start < span[1] and span[0] < finding.end


def _best_overlap(finding: Finding, entries: Iterable[dict[str, Any]]) -> dict[str, Any]:
    return max(entries, key=lambda item: _iou(finding.start, finding.end, *item["span"]))


def _iou(left_start: int, left_end: int, right_start: int, right_end: int) -> float:
    intersection = max(0, min(left_end, right_end) - max(left_start, right_start))
    union = max(left_end, right_end) - min(left_start, right_start)
    return intersection / union if union else 0.0


def _ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 3) if denominator else 0.0


def _f1(tp: int, fp: int, fn: int) -> float:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0
