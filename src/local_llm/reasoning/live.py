"""Live reasoning-efficiency benchmark against an OpenAI-compatible backend."""
from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from ..client import LocalLLMClient
from ..instructions import InstructionSet, token_estimate
from ..models import AskResult
from .detector import DetectorConfig, analyze_trace
from .models import Trace, Turn

REPO = Path(__file__).resolve().parents[3]
BENCH = REPO / "benchmarks" / "reasoning_efficiency"

SWEEP_SAMPLING: dict[str, dict[str, float]] = {
    "B0": {"temperature": 1.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    "P1": {"temperature": 1.0, "presence_penalty": 0.3, "repetition_penalty": 1.0},
    "P2": {"temperature": 1.0, "presence_penalty": 0.5, "repetition_penalty": 1.0},
    "P3": {"temperature": 1.0, "presence_penalty": 1.0, "repetition_penalty": 1.0},
    "P4": {"temperature": 1.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
    "R1": {"temperature": 1.0, "presence_penalty": 0.0, "repetition_penalty": 1.03},
    "R2": {"temperature": 1.0, "presence_penalty": 0.0, "repetition_penalty": 1.05},
    "R3": {"temperature": 1.0, "presence_penalty": 0.0, "repetition_penalty": 1.10},
    "T1": {"temperature": 0.85, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    "T2": {"temperature": 0.70, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    "T3": {"temperature": 1.15, "presence_penalty": 0.0, "repetition_penalty": 1.0},
}

_ANSWER = re.compile(r"ANSWER:\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
_CODE_BLOCK = re.compile(r"```.*?```", re.S)
_JP = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\u3005\u3006]")
_KANA = re.compile(r"[\u3040-\u30ff]")
_LATIN = re.compile(r"[A-Za-z]")
_SENTENCE = re.compile(r"[^。！？.!?]+[。！？.!?]?")


def language_metrics(text: str) -> dict[str, float]:
    """Heuristic language mix proxy. Not a substitute for human evaluation."""
    body = _CODE_BLOCK.sub(" ", text)
    jp = len(_JP.findall(body))
    kana = len(_KANA.findall(body))
    latin = len(_LATIN.findall(body))
    letters = jp + latin
    if letters == 0:
        return {"japanese_char_ratio": 0.0, "multilingual_mixing_rate": 0.0,
                "japanese_naturalness_proxy": 0.0, "mean_sentence_chars": 0.0}
    japanese_ratio = jp / letters
    mixing = latin / letters
    kana_ratio = kana / jp if jp else 0.0
    sentences = [part.strip() for part in _SENTENCE.findall(body) if part.strip()]
    mean_length = sum(len(part) for part in sentences) / len(sentences) if sentences else 0.0
    length_score = 1.0 if 15 <= mean_length <= 90 else max(0.0, 1.0 - abs(mean_length - 50) / 100)
    naturalness = 0.5 * kana_ratio + 0.3 * japanese_ratio + 0.2 * length_score
    return {
        "japanese_char_ratio": round(japanese_ratio, 3),
        "multilingual_mixing_rate": round(mixing, 3),
        "japanese_naturalness_proxy": round(naturalness, 3),
        "mean_sentence_chars": round(mean_length, 1),
    }


def load_cases(path: Path | None = None) -> list[dict[str, Any]]:
    return json.loads((path or BENCH / "cases.json").read_text())


def judge(case: dict[str, Any], text: str) -> tuple[bool, str]:
    lowered = text.lower()
    if "expect_all" in case:
        missing = [needle for needle in case["expect_all"] if needle.lower() not in lowered]
        return not missing, f"missing: {missing}" if missing else "all expected tokens found"
    if "expect_any" in case:
        found = [needle for needle in case["expect_any"] if needle.lower() in lowered]
        return bool(found), f"matched: {found}" if found else f"none of {case['expect_any']}"
    if "answer" in case:
        values = [float(item) for item in _ANSWER.findall(text)]
        if not values:
            return False, "no ANSWER marker"
        tolerance = float(case.get("tolerance", 0.0))
        expected = float(case["answer"])
        ok = abs(values[-1] - expected) <= tolerance + 1e-9
        return ok, f"got {values[-1]} expected {expected}"
    return bool(text.strip()), "non-empty answer" if text.strip() else "empty answer"


@dataclass
class LiveCaseResult:
    case: str
    run: int
    ok: bool
    detail: str
    answer: str
    reasoning: str
    seconds: float
    finish_reason: str | None
    report: dict[str, Any] = field(default_factory=dict)
    reasoning_tokens: int | None = None
    answer_tokens: int | None = None


def run_case(
    client: LocalLLMClient,
    case: dict[str, Any],
    *,
    effort: str,
    run: int,
    sampling: dict[str, float] | None,
    max_tokens: int,
    timeout: float | None,
    detector_config: DetectorConfig,
    system_suffix: str = "",
) -> LiveCaseResult:
    started = time.monotonic()
    result: AskResult = client.ask(
        case["prompt"],
        effort=effort,
        system=system_suffix or None,
        max_tokens=int(case.get("max_tokens", max_tokens)),
        sampling=sampling,
        timeout=timeout,
    )
    seconds = time.monotonic() - started
    ok, detail = judge(case, result.text)
    completion = result.usage.completion_tokens
    reasoning_tokens = result.usage.reasoning_tokens
    answer_tokens = (
        completion - reasoning_tokens
        if completion is not None and reasoning_tokens is not None
        else completion
    )
    turn = Turn(
        reasoning=result.reasoning,
        answer=result.text,
        finish_reason=result.finish_reason,
        elapsed_seconds=round(seconds, 3),
        metadata={
            "reasoning_tokens": reasoning_tokens,
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": completion,
            "answer_tokens": answer_tokens,
        },
    )
    trace = Trace(
        trace_id=f"{case['id']}-r{run}",
        backend=client.backend.name,
        model=result.model,
        effort=effort,
        turns=(turn,),
        metadata={"task_success": ok},
    )
    report = analyze_trace(trace, detector_config)
    report.task_success = ok
    return LiveCaseResult(
        case=case["id"],
        run=run,
        ok=ok,
        detail=detail,
        answer=result.text,
        reasoning=result.reasoning,
        seconds=round(seconds, 3),
        finish_reason=result.finish_reason,
        report={**report.to_dict(), "language": language_metrics(result.text)},
        reasoning_tokens=reasoning_tokens,
        answer_tokens=answer_tokens,
    )


def summarize(results: Sequence[LiveCaseResult]) -> dict[str, Any]:
    if not results:
        return {"n": 0}
    loop_flags = [bool(item.report.get("loop_detected")) for item in results]
    seconds = [item.seconds for item in results]
    redundant = [item.report.get("estimated_redundant_token_ratio") or 0.0 for item in results]
    languages = [item.report.get("language") or {} for item in results]
    reasoning = [
        item.report.get("reasoning_tokens") or item.report.get("total_tokens") or 0
        for item in results
    ]

    def percentile(values: Sequence[float], fraction: float) -> float:
        ordered = sorted(values)
        index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
        return ordered[index]

    return {
        "n": len(results),
        "accuracy": round(sum(item.ok for item in results) / len(results), 3),
        "loop_rate": round(sum(loop_flags) / len(results), 3),
        "mean_seconds": round(statistics.mean(seconds), 2),
        "median_seconds": round(statistics.median(seconds), 2),
        "p95_seconds": round(percentile(seconds, 0.95), 2),
        "mean_reasoning_tokens": round(statistics.mean(reasoning), 1),
        "median_reasoning_tokens": round(statistics.median(reasoning), 1),
        "p95_reasoning_tokens": round(percentile(reasoning, 0.95), 1),
        "mean_redundant_token_ratio": round(statistics.mean(redundant), 3),
        "no_answer_rate": round(sum(not item.answer.strip() for item in results) / len(results), 3),
        "hit_max_tokens": sum(item.finish_reason == "length" for item in results),
        "mean_answer_tokens": round(statistics.mean(item.answer_tokens or 0 for item in results), 1),
        "mean_reasoning_overhead": round(statistics.mean(
            (item.report.get("reasoning_tokens") or 0) / max(item.answer_tokens or 1, 1)
            for item in results
        ), 3),
        "mean_japanese_char_ratio": round(statistics.mean(item.get("japanese_char_ratio", 0.0) for item in languages), 3),
        "mean_multilingual_mixing_rate": round(statistics.mean(item.get("multilingual_mixing_rate", 0.0) for item in languages), 3),
        "mean_japanese_naturalness_proxy": round(statistics.mean(item.get("japanese_naturalness_proxy", 0.0) for item in languages), 3),
    }


def run_suite(
    client: LocalLLMClient,
    *,
    effort: str,
    runs: int = 1,
    limit: int | None = None,
    sampling: dict[str, float] | None = None,
    max_tokens: int = 2400,
    timeout: float | None = None,
    detector_config: DetectorConfig | None = None,
    label: str = "baseline",
    system_suffix: str = "",
) -> dict[str, Any]:
    cases = load_cases()
    if limit:
        cases = cases[:limit]
    results: list[LiveCaseResult] = []
    for case in cases:
        for run in range(runs):
            results.append(run_case(
                client, case, effort=effort, run=run, sampling=sampling,
                max_tokens=max_tokens, timeout=timeout,
                detector_config=detector_config or DetectorConfig(),
                system_suffix=system_suffix,
            ))
    return {
        "label": label,
        "backend": client.backend.name,
        "model": client.backend.model,
        "effort": effort,
        "sampling": sampling,
        "system_suffix_present": bool(system_suffix),
        "system_suffix_tokens": token_estimate(system_suffix),
        "summary": summarize(results),
        "results": [asdict(item) for item in results],
    }


def run_sampling_sweep(
    client: LocalLLMClient,
    *,
    effort: str,
    runs: int = 1,
    limit: int | None = None,
    max_tokens: int = 2400,
    timeout: float | None = None,
    system_suffix: str = "",
    configs: list[str] | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name in (configs or list(SWEEP_SAMPLING)):
        sampling = SWEEP_SAMPLING[name]
        suite = run_suite(
            client, effort=effort, runs=runs, limit=limit, sampling=sampling,
            max_tokens=max_tokens, timeout=timeout, label=name,
            system_suffix=system_suffix,
        )
        rows.append({"config": name, "sampling": sampling, **suite["summary"]})
    return {"sweep": "sampling", "effort": effort, "rows": rows}


def run_instruction_sweep(
    client: LocalLLMClient,
    *,
    effort: str,
    runs: int = 1,
    limit: int | None = None,
    max_tokens: int = 2400,
    timeout: float | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name in ("none", "anti-loop", "japanese", "both"):
        instructions = InstructionSet.parse(name)
        suffix = instructions.suffix()
        suite = run_suite(
            client, effort=effort, runs=runs, limit=limit, max_tokens=max_tokens,
            timeout=timeout, label=name, system_suffix=suffix,
        )
        rows.append({
            "condition": name,
            "instructions": list(instructions.names),
            "system_suffix_tokens": token_estimate(suffix),
            "results": suite["results"],
            **suite["summary"],
        })
    return {"sweep": "instructions", "effort": effort, "rows": rows}


def result_dir(base: Path | None = None) -> Path:
    return (base or REPO / "benchmarks" / "results" / "reasoning") / datetime.now().strftime("%Y%m%d")


def save_payload(payload: dict[str, Any], name: str, out_dir: Path | None = None) -> tuple[Path, Path]:
    directory = out_dir or result_dir()
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{name}.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    md_path = directory / f"{name}.md"
    md_path.write_text(_markdown(payload, name))
    return json_path, md_path


def save_traces(results: Sequence[LiveCaseResult], out_dir: Path | None = None) -> Path:
    directory = (out_dir or result_dir()) / "traces"
    directory.mkdir(parents=True, exist_ok=True)
    for index, item in enumerate(results):
        path = directory / f"{item.case}-r{item.run}.json"
        path.write_text(json.dumps({
            "case": item.case,
            "run": item.run,
            "answer": item.answer,
            "report": item.report,
            "ok": item.ok,
            "detail": item.detail,
        }, ensure_ascii=False, indent=1))
    return directory


def save_traces_from_payload(results: Sequence[dict[str, Any]], out_dir: Path | None = None) -> Path:
    directory = (out_dir or result_dir()) / "traces"
    directory.mkdir(parents=True, exist_ok=True)
    for item in results:
        path = directory / f"{item['case']}-r{item['run']}.json"
        path.write_text(json.dumps(item, ensure_ascii=False, indent=1))
    return directory


def _markdown(payload: dict[str, Any], name: str) -> str:
    lines = [f"# {name}", ""]
    if "rows" in payload:
        rows = payload["rows"]
        label = "condition" if rows and "condition" in rows[0] else "config"
        columns = [
            "accuracy", "loop_rate", "mean_seconds", "p95_seconds",
            "mean_reasoning_tokens", "mean_redundant_token_ratio",
            "mean_multilingual_mixing_rate", "mean_japanese_naturalness_proxy",
            "system_suffix_tokens",
        ]
        lines += ["| " + " | ".join([label, *columns]) + " |",
                  "|" + "---|" * (len(columns) + 1)]
        for row in rows:
            values = [str(row.get(column, "-")) for column in columns]
            lines.append("| " + " | ".join([str(row.get(label, "-")), *values]) + " |")
    elif "summary" in payload:
        summary = payload["summary"]
        lines += ["| metric | value |", "|---|---|"]
        lines += [f"| {key} | {value} |" for key, value in summary.items()]
    else:
        lines.append(json.dumps(payload, ensure_ascii=False, indent=1)[:4000])
    return "\n".join(lines) + "\n"
