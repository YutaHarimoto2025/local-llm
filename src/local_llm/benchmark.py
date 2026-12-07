"""Short quality benchmarks and parallel/performance measurements."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from .client import LocalLLMClient
from .config import SAMPLING, load_settings
from .errors import Preempted, ResourceBusy, UnsupportedFeature
from .instructions import InstructionSet
from .models import AskResult
from .reasoning.detector import DetectorConfig, analyze_trace
from .reasoning import agent as reasoning_agent
from .reasoning import evaluation as reasoning_evaluation
from .reasoning import live as reasoning_live

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / "benchmarks"


@dataclass
class CaseResult:
    suite: str
    case: str
    effort: str
    run: int
    ok: bool
    format_ok: bool
    repetition: float
    hit_max: bool
    has_answer: bool
    seconds: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    detail: str = ""
    sandbox: str = ""
    domain: str = ""
    difficulty: str = ""
    split: str = ""
    timed_out: bool = False
    loop: bool = False


SUITE_CASES = {
    "quality": Path("quality/cases.json"),
    "quality-dev": Path("quality/dev/cases.json"),
}


def _load_cases(suite: str) -> list[dict[str, Any]]:
    path = BENCH / SUITE_CASES.get(suite, Path(suite) / "cases.json")
    return json.loads(path.read_text())


def _answers(text: str) -> list[float]:
    return [float(value) for value in re.findall(r"ANSWER:\s*([-+]?\d+(?:\.\d+)?)", text, re.I)]


def _last_number(text: str) -> float | None:
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
    return float(numbers[-1]) if numbers else None


def _normalize_choice(value: str) -> str:
    value = value.strip().lower()
    value = value.replace("θ", "theta").replace("²", "^2").replace("³", "^3")
    value = value.replace("**", "^").replace(" ", "")
    return value.strip(".,;:'\"()[]")


def _choice_ok(case: dict[str, Any], text: str) -> tuple[bool, str]:
    answers = re.findall(r"ANSWER:\s*([^\n]+)", text, re.I)
    value = answers[-1] if answers else text.strip().splitlines()[-1] if text.strip() else ""
    expected = _normalize_choice(str(case["answer"]))
    got = _normalize_choice(value)
    return got == expected or expected in got, f"got {got!r} expected {expected!r}"


def _answer_ok(case: dict[str, Any], text: str) -> tuple[bool, str]:
    tolerance = float(case.get("tolerance", 0.0))
    expected = float(case["answer"])
    answers = _answers(text)
    if answers and len(set(round(a, 6) for a in answers)) > 1:
        return False, f"contradictory answers: {answers}"
    value = answers[-1] if answers else _last_number(text)
    if value is None:
        return False, "no numeric answer"
    ok = abs(value - expected) <= tolerance + 1e-9
    return ok, f"got {value} expected {expected}"


def _repetition(text: str, size: int = 8) -> float:
    words = re.findall(r"\w+", text.lower())
    grams = [tuple(words[index:index + size]) for index in range(max(0, len(words) - size + 1))]
    if not grams:
        return 0.0
    counts: dict[tuple[str, ...], int] = {}
    for gram in grams:
        counts[gram] = counts.get(gram, 0) + 1
    return round(max(counts.values()) / len(grams), 3)


def _extract_code(text: str, entry: str) -> str:
    fenced = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    candidate = "\n".join(fenced) if fenced else text
    if f"def {entry}" not in candidate:
        match = re.search(rf"def {entry}\b.*", candidate, re.S)
        candidate = match.group(0) if match else candidate
    return candidate.strip()


BWRAP = shutil.which("bwrap")


def _sandbox_command(root: Path) -> list[str]:
    return [
        str(BWRAP), "--die-with-parent", "--new-session", "--unshare-all",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--symlink", "usr/bin", "/bin",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--bind", str(root), str(root), "--chdir", str(root),
        "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "HOME", str(root), "--setenv", "LANG", "C.UTF-8",
        "/usr/bin/python3", "-I", "test_solution.py",
    ]


def _run_code(code: str, tests: str, timeout: float = 6.0) -> tuple[bool, str, str]:
    with tempfile.TemporaryDirectory(prefix="local-llm-bench-") as directory:
        root = Path(directory)
        (root / "solution.py").write_text(code + "\n")
        (root / "test_solution.py").write_text(
            "import os, sys\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
            "from solution import *\n\n" + tests + "\n"
        )
        if BWRAP:
            command = _sandbox_command(root)
            env = None
            sandbox = "bwrap"
        else:
            command = [sys.executable, "-I", "test_solution.py"]
            env = {"PATH": "/usr/bin:/bin", "HOME": directory, "LANG": "C.UTF-8"}
            sandbox = "degraded"
        try:
            proc = subprocess.run(
                command,
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout", sandbox
        if proc.returncode == 0:
            return True, "tests passed", sandbox
        return False, (proc.stderr or proc.stdout).strip()[-300:], sandbox


def _reasoning_token_count(client: LocalLLMClient, text: str) -> int | None:
    """Tokenize reasoning when the backend omits completion_tokens_details.

    llama-server reports only completion_tokens, so the thought length is
    measured with the same tokenizer over HTTP. LM Studio without /tokenize
    simply returns None.
    """
    if not text:
        return None
    base = client.backend.base_url.rstrip("/")
    root = base[: -len("/v1")] if base.endswith("/v1") else base
    request = urllib.request.Request(
        root + "/tokenize",
        data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            tokens = json.loads(response.read()).get("tokens")
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return len(tokens) if isinstance(tokens, list) else None


def _judge(client: LocalLLMClient, case: dict[str, Any], effort: str, run: int, suite: str) -> CaseResult:
    image = case.get("image")
    difficulty = str(case.get("difficulty", ""))
    timeout = case.get("timeout_s") or (300.0 if difficulty == "hard" else 180.0)
    started = time.monotonic()
    try:
        result: AskResult = client.ask(
            case["prompt"],
            effort=effort,
            images=[BENCH / "fixtures" / image] if image else None,
            max_tokens=int(case.get("max_tokens") or {
                "easy": 4096, "medium": 6144, "hard": 8192,
            }.get(difficulty, 4096)),
            timeout=timeout,
        )
    except (Preempted, ResourceBusy, UnsupportedFeature):
        raise
    except Exception as exc:  # noqa: BLE001 - one failed case must not abort the suite
        timed_out = "timed out" in str(exc).lower() or isinstance(exc, TimeoutError)
        return CaseResult(
            suite=suite, case=case["id"], effort=effort, run=run, ok=False,
            format_ok=False, repetition=0.0, hit_max=False, has_answer=False,
            seconds=round(time.monotonic() - started, 2), detail=f"{type(exc).__name__}: {exc}",
            domain=str(case.get("domain", "")), difficulty=difficulty,
            split=str(case.get("split", "")), timed_out=timed_out,
        )
    text = result.text
    combined = result.reasoning + "\n" + text
    kind = case.get("kind", "text")
    format_ok = bool(text.strip())
    ok = False
    detail = ""
    sandbox = ""
    if kind == "code":
        code = _extract_code(text, case["entry"])
        ok, detail, sandbox = _run_code(code, case["tests"])
        format_ok = "def " in code and "```" not in text
    elif kind == "json":
        try:
            payload = json.loads(re.sub(r"^```(?:json)?|\`\`\`$", "", text.strip()))
            ok = all(payload.get(key) == value for key, value in case["json_keys"].items())
            detail = json.dumps(payload, ensure_ascii=False)[:200]
        except (json.JSONDecodeError, AttributeError) as exc:
            ok, detail = False, f"invalid json: {exc}"
        format_ok = not text.strip().startswith("```")
    elif kind == "choice":
        ok, detail = _choice_ok(case, text)
        format_ok = bool(re.search(r"ANSWER:", text, re.I))
    elif "expect_all" in case:
        lowered = text.lower()
        missing = [needle for needle in case["expect_all"] if needle.lower() not in lowered]
        ok = not missing
        detail = f"missing: {missing}" if missing else "all expected tokens found"
    elif "answer" in case:
        ok, detail = _answer_ok(case, text)
        format_ok = bool(_answers(text)) or text.rstrip().endswith("ANSWER:")
    repetition = _repetition(combined)
    reasoning_tokens = result.usage.reasoning_tokens
    if reasoning_tokens is None:
        reasoning_tokens = _reasoning_token_count(client, result.reasoning) if result.reasoning else 0
    return CaseResult(
        suite=suite,
        case=case["id"],
        effort=effort,
        run=run,
        ok=ok,
        format_ok=format_ok,
        repetition=repetition,
        hit_max=result.finish_reason == "length",
        has_answer=bool(text.strip()),
        seconds=round(result.total_s, 2),
        prompt_tokens=result.usage.prompt_tokens,
        output_tokens=result.usage.completion_tokens,
        reasoning_tokens=reasoning_tokens,
        detail=detail,
        sandbox=sandbox,
        domain=str(case.get("domain", "")),
        difficulty=difficulty,
        split=str(case.get("split", "")),
        loop=repetition >= 0.3,
    )


def run_suite(
    client: LocalLLMClient,
    suite: str,
    *,
    effort: str | None = None,
    runs: int = 1,
    limit: int | None = None,
    ids: Sequence[str] | None = None,
) -> list[CaseResult]:
    cases = _load_cases(suite)
    if ids:
        selected = set(ids)
        cases = [case for case in cases if case["id"] in selected]
    if limit:
        cases = cases[:limit]
    results: list[CaseResult] = []
    for case in cases:
        for run in range(runs):
            results.append(_judge(client, case, effort or client.effort, run, suite))
    return results


def _sampler(stop: threading.Event, samples: list[dict[str, Any]]) -> None:
    while not stop.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu,power.draw",
                 "--format=csv,noheader,nounits"],
                text=True, timeout=3,
            )
            gpus: dict[int, dict[str, Any]] = {}
            for line in out.strip().splitlines():
                index, used, total, util, power = (part.strip() for part in line.split(","))
                gpus[int(index)] = {
                    "used": int(used), "total": int(total),
                    "util": int(util) if util.isdigit() else None,
                    "power": float(power) if power.replace(".", "").isdigit() else None,
                }
            samples.append({
                "t": time.monotonic(),
                "gpus": gpus,
                "total_used": sum(info["used"] for info in gpus.values()),
            })
        except Exception:  # noqa: BLE001 - sampling is best effort
            pass
        time.sleep(0.5)


def _measure_stream(client: LocalLLMClient, prompt: str, effort: str, max_tokens: int) -> dict[str, Any]:
    started = time.monotonic()
    result: AskResult | None = None
    for event in client.stream(prompt, effort=effort, max_tokens=max_tokens):
        if event.kind == "done":
            result = event.result
    if result is None:
        raise RuntimeError("no result")
    total = time.monotonic() - started
    generated = result.usage.completion_tokens or 0
    decode = None
    if result.ttft_s is not None and total > result.ttft_s and generated > 0:
        decode = generated / (total - result.ttft_s)
    return {
        "ttft_s": round(result.ttft_s, 3) if result.ttft_s is not None else None,
        "total_s": round(total, 3),
        "prompt_tokens": result.usage.prompt_tokens,
        "completion_tokens": result.usage.completion_tokens,
        "ttft_tps": round((result.usage.prompt_tokens or 0) / result.ttft_s, 0) if result.ttft_s else None,
        "decode_tps": round(decode, 1) if decode else None,
        "text_head": result.text[:40],
    }


def run_parallel(
    client: LocalLLMClient,
    *,
    efforts: Sequence[str] = ("high",),
    parallel: Sequence[int] = (1, 2, 3, 4),
    max_parallel: int = 4,
    detailed: bool = False,
) -> dict[str, Any]:
    prompt = "Write the first 40 prime numbers separated by commas."
    samples: list[dict[str, int]] = []
    stop = threading.Event()
    thread = threading.Thread(target=_sampler, args=(stop, samples), daemon=True)
    thread.start()
    rows = []
    try:
        for effort in efforts:
            for size in parallel:
                started = time.monotonic()
                with __import__("concurrent.futures").futures.ThreadPoolExecutor(max_workers=size) as pool:
                    futures = [pool.submit(_measure_stream, client, prompt, effort, 128) for _ in range(size)]
                    per_request = [future.result() for future in futures]
                wall = time.monotonic() - started
                total_tokens = sum(item["completion_tokens"] or 0 for item in per_request)
                rows.append({
                    "effort": effort,
                    "parallel": size,
                    "wall_s": round(wall, 2),
                    "aggregate_tps": round(total_tokens / wall, 1),
                    "per_request": per_request,
                })
    finally:
        stop.set()
        thread.join(timeout=3)
    peak: dict[int, dict[str, Any]] = {}
    for sample in samples:
        for index, info in sample["gpus"].items():
            entry = peak.setdefault(index, {"used_max": 0, "total": info["total"], "min_free": info["total"],
                                            "util_max": 0, "power_max": 0.0})
            entry["used_max"] = max(entry["used_max"], info["used"])
            entry["min_free"] = min(entry["min_free"], info["total"] - info["used"])
            entry["util_max"] = max(entry["util_max"], info["util"] or 0)
            entry["power_max"] = max(entry["power_max"], info["power"] or 0.0)
    peak_total: dict[str, Any] | None = None
    if samples:
        busiest = max(samples, key=lambda item: item["total_used"])
        peak_total = {
            "used_mb": busiest["total_used"],
            "at_s": round(busiest["t"] - samples[0]["t"], 1),
            "per_gpu": {str(index): info["used"] for index, info in busiest["gpus"].items()},
        }
    lengths: list[dict[str, Any]] = []
    near_capacity: list[dict[str, Any]] = []
    if detailed:
        filler = "The inspection log records routine results for the assembly line. "
        for target_tokens in (16_000, 64_000, 128_000, 256_000):
            text = filler * (int(target_tokens * 6.5) // len(filler)) + "\nSummarize in one sentence."
            try:
                lengths.append({"target_tokens": target_tokens, **_measure_stream(client, text, "high", 64)})
            except Exception as exc:  # noqa: BLE001 - keep partial results
                lengths.append({"target_tokens": target_tokens, "error": str(exc)})
                break
        free_mb = _free_vram()
        if free_mb and min(free_mb.values()) < 1500:
            near_capacity.append({"skipped": "insufficient free VRAM", "free_mb": free_mb})
        else:
            text = filler * (int(88_000 * 6.5) // len(filler)) + "\nSummarize in one sentence."
            try:
                started = time.monotonic()
                with __import__("concurrent.futures").futures.ThreadPoolExecutor(max_workers=4) as pool:
                    futures = [pool.submit(_measure_stream, client, text, "high", 16) for _ in range(4)]
                    near_capacity = [future.result() for future in futures]
                wall = time.monotonic() - started
                near_capacity = [{"wall_s": round(wall, 2), "requests": near_capacity}]
            except Exception as exc:  # noqa: BLE001
                near_capacity = [{"error": str(exc)}]
    return {
        "parallel": rows,
        "peak_vram": peak,
        "peak_total_vram": peak_total,
        "context_lengths": lengths,
        "near_capacity_4x88k": near_capacity,
    }


def _free_vram() -> dict[int, int] | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
    except Exception:  # noqa: BLE001
        return None
    free: dict[int, int] = {}
    for line in out.strip().splitlines():
        index, total, used = (int(part.strip()) for part in line.split(","))
        free[index] = total - used
    return free


def _meta(client: LocalLLMClient, effort: str | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "backend": client.backend.name,
        "model": client.backend.model,
        "base_url": client.backend.base_url,
        "effort": effort or client.effort,
        "sampling": SAMPLING,
    }
    version_file = Path.home() / ".lmstudio" / ".internal" / "historical-version-info.json"
    if version_file.exists():
        data = json.loads(version_file.read_text())
        targets = data.get("targetHistories") or []
        if targets:
            meta["lmstudio_version"] = f"{targets[0].get('lastRecordedAppVersion')} Build {targets[0].get('lastRecordedAppBuildNumber', targets[0].get('lastRecordedAppBuildVersion'))}"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
            text=True, timeout=5,
        )
        meta["gpus"] = [line.strip() for line in out.strip().splitlines()]
    except Exception:  # noqa: BLE001
        pass
    try:
        with urllib.request.urlopen("http://127.0.0.1:1234/api/v1/models", timeout=5) as response:
            models = json.loads(response.read()).get("models", [])
        for model in models:
            if model.get("key") == client.settings.model and model.get("loaded_instances"):
                config = model["loaded_instances"][0].get("config", {})
                meta["context_length"] = config.get("context_length")
                meta["parallel"] = config.get("parallel")
                meta["kv_cache"] = {"k": "q4_0", "v": "q4_0", "unified": True}
                break
    except Exception:  # noqa: BLE001
        pass
    return meta


def _breakdown(rows: Sequence[CaseResult], attribute: str) -> dict[str, Any]:
    groups: dict[str, list[CaseResult]] = {}
    for row in rows:
        key = getattr(row, attribute) or "unknown"
        groups.setdefault(key, []).append(row)
    return {
        key: {
            "n": len(group),
            "accuracy": round(sum(item.ok for item in group) / len(group), 3),
            "mean_seconds": round(statistics.mean(item.seconds for item in group), 2),
            "mean_reasoning_tokens": round(
                statistics.mean(item.reasoning_tokens or 0 for item in group), 1),
        }
        for key, group in sorted(groups.items())
    }


def _summary(results: Sequence[CaseResult]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[CaseResult]] = {}
    for result in results:
        grouped.setdefault((result.suite, result.effort), []).append(result)
    summary: dict[str, Any] = {}
    for (suite, effort), rows in grouped.items():
        summary[f"{suite}:{effort}"] = {
            "n": len(rows),
            "accuracy": round(sum(row.ok for row in rows) / len(rows), 3),
            "format_rate": round(sum(row.format_ok for row in rows) / len(rows), 3),
            "mean_seconds": round(statistics.mean(row.seconds for row in rows), 2),
            "mean_output_tokens": round(statistics.mean(row.output_tokens or 0 for row in rows), 1),
            "mean_reasoning_tokens": round(statistics.mean(row.reasoning_tokens or 0 for row in rows), 1),
            "max_repetition": max(row.repetition for row in rows),
            "hit_max_tokens": sum(row.hit_max for row in rows),
            "timeout_rate": round(sum(row.timed_out for row in rows) / len(rows), 3),
            "loop_rate": round(sum(row.loop for row in rows) / len(rows), 3),
            "by_domain": _breakdown(rows, "domain"),
            "by_difficulty": _breakdown(rows, "difficulty"),
        }
    return summary


def _save(payload: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"bench-{stamp}.json"
    md_path = out_dir / f"bench-{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    lines = ["# Local LLM benchmark", "", f"- {payload['meta']['timestamp']}",
             f"- backend: {payload['meta'].get('backend', '')}",
             f"- model: {payload['meta']['model']}",
             f"- effort: {payload['meta'].get('effort', '')}"]
    case_set = payload.get("case_set") or {}
    if case_set:
        lines += [f"- case set: {case_set['path']} ({case_set['n']} cases)",
                  f"- version: {case_set.get('version') or 'unknown'}",
                  f"- sha256: {case_set['sha256']}"]
    lines.append("")
    summary = payload.get("summary") or {}
    if summary:
        lines += ["| suite:effort | n | accuracy | format | sec | out tok | reasoning tok | timeout | loop |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for key, value in summary.items():
            lines.append(f"| {key} | {value['n']} | {value['accuracy']} | {value['format_rate']} | "
                         f"{value['mean_seconds']} | {value['mean_output_tokens']} | "
                         f"{value['mean_reasoning_tokens']} | {value.get('timeout_rate', 0)} | "
                         f"{value.get('loop_rate', 0)} |")
        for key, value in summary.items():
            for attribute in ("by_domain", "by_difficulty"):
                breakdown = value.get(attribute) or {}
                if not breakdown:
                    continue
                lines += ["", f"| {key} {attribute} | n | accuracy | sec | reasoning tok |",
                          "|---|---|---|---|---|"]
                for name, row in breakdown.items():
                    lines.append(f"| {name} | {row['n']} | {row['accuracy']} | "
                                 f"{row['mean_seconds']} | {row['mean_reasoning_tokens']} |")
    performance = payload.get("performance")
    if performance:
        lines += ["", "| effort | parallel | wall s | aggregate tok/s |", "|---|---|---|---|"]
        for row in performance["parallel"]:
            lines.append(f"| {row['effort']} | {row['parallel']} | {row['wall_s']} | {row['aggregate_tps']} |")
    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path


REASONING_CONFIG = REPO / "configs" / "reasoning-benchmark.toml"
REASONING_ROOT = BENCH / "reasoning_efficiency"


def _reasoning_config() -> dict[str, Any]:
    if not REASONING_CONFIG.exists():
        return {}
    with REASONING_CONFIG.open("rb") as handle:
        return tomllib.load(handle)


def _detector_config() -> DetectorConfig:
    section = _reasoning_config().get("detector") or {}
    allowed = {
        "min_sentence_tokens": int,
        "sentence_similarity": float,
        "claim_similarity": float,
        "min_paragraph_tokens": int,
        "min_loop_confidence": float,
        "min_loop_tokens": int,
        "termination_min_after": int,
        "stall_tokens": int,
        "plan_similarity": float,
        "intent_similarity": float,
        "hypothesis_similarity": float,
    }
    values = {
        key: convert(section[key])
        for key, convert in allowed.items()
        if key in section
    }
    return DetectorConfig(**values)


def _reasoning_out_dir(out_dir: Path | None) -> Path:
    if out_dir is not None:
        return out_dir
    return reasoning_live.result_dir()


def run_reasoning_detector(
    *,
    trace_path: str | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    directory = _reasoning_out_dir(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if trace_path:
        trace_file = Path(trace_path)
        report = analyze_trace(json.loads(trace_file.read_text()), _detector_config())
        payload = {"trace": str(trace_file), "report": report.to_dict()}
        path = directory / "trace_analysis.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
        print(f"trace {report.trace_id}: loop={report.loop_detected} types={report.loop_types} "
              f"score={report.loop_score} redundant={report.estimated_redundant_token_ratio}")
        print(f"saved {path}")
        return {"ok": True, "json": str(path), "report": payload["report"]}
    payload = reasoning_evaluation.evaluate(REASONING_ROOT, _detector_config())
    json_path, md_path = reasoning_live.save_payload(payload, "detector_evaluation", directory)
    metrics = payload["metrics"]
    print(f"detector: precision={metrics['precision']} recall={metrics['recall']} "
          f"f1={metrics['f1']} fpr={metrics['false_positive_rate']} "
          f"tp={metrics['true_positives']} fp={metrics['false_positives']} fn={metrics['false_negatives']}")
    print(f"saved {json_path}")
    return {"ok": True, "json": str(json_path), "md": str(md_path), "metrics": metrics}


def _backend_names(requested: str) -> list[str]:
    settings = load_settings()
    names = sorted(settings.backends) if requested == "all" else [requested]
    for name in names:
        if name not in settings.backends:
            raise UnsupportedFeature(
                f"backend {name!r} is not defined in configs/local-llm.toml; "
                f"configured: {sorted(settings.backends)}"
            )
    if not names:
        raise UnsupportedFeature("no backend configured in configs/local-llm.toml")
    return names


def run_reasoning_efficiency(
    *,
    backend: str,
    effort: str,
    runs: int,
    quick: bool,
    sweep: str | None,
    out_dir: Path | None,
    limit: int | None,
    max_tokens: int,
    timeout: float | None,
    instructions: str = "none",
    sampling_configs: list[str] | None = None,
) -> dict[str, Any]:
    directory = _reasoning_out_dir(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    base_settings = load_settings()
    for name in _backend_names(backend):
        backend_spec = base_settings.backends[name]
        if effort not in backend_spec.efforts:
            raise UnsupportedFeature(
                f"backend {name} supports only {backend_spec.efforts}; got {effort!r}")
        settings = replace(
            base_settings,
            default_effort=effort,
            request_timeout=float(timeout or base_settings.request_timeout),
        )
        client = LocalLLMClient(settings=settings, backend=name)
        case_limit = limit if limit is not None else (3 if quick else None)
        case_runs = 1 if quick else max(1, runs)
        detector_config = _detector_config()
        instruction_set = InstructionSet.parse(instructions)
        if sweep == "instructions":
            payload = reasoning_live.run_instruction_sweep(
                client, effort=effort, runs=case_runs, limit=case_limit,
                max_tokens=max_tokens, timeout=timeout,
            )
            payload["detector"] = detector_config.__dict__
            json_path, _ = reasoning_live.save_payload(
                payload, f"{name}_instruction_sweep", directory)
            for row in payload["rows"]:
                print(f"{name} {row['condition']}: acc={row['accuracy']} loop={row['loop_rate']} "
                      f"mix={row['mean_multilingual_mixing_rate']} jp={row['mean_japanese_char_ratio']} "
                      f"natural={row['mean_japanese_naturalness_proxy']} "
                      f"mean_s={row['mean_seconds']} suffix={row['system_suffix_tokens']}")
            saved.append(str(json_path))
            continue
        if sweep == "sampling":
            payload = reasoning_live.run_sampling_sweep(
                client, effort=effort, runs=case_runs, limit=case_limit,
                max_tokens=max_tokens, timeout=timeout,
                system_suffix=instruction_set.suffix(), configs=sampling_configs,
            )
            payload["detector"] = detector_config.__dict__
            json_path, _ = reasoning_live.save_payload(
                payload, f"{name}_sampling_sweep", directory)
            for row in payload["rows"]:
                print(f"{name} {row['config']}: acc={row['accuracy']} loop={row['loop_rate']} "
                      f"mean_s={row['mean_seconds']} p95_s={row['p95_seconds']} "
                      f"reasoning={row['mean_reasoning_tokens']} redundant={row['mean_redundant_token_ratio']}")
            saved.append(str(json_path))
            continue
        payload = reasoning_live.run_suite(
            client, effort=effort, runs=case_runs, limit=case_limit,
            max_tokens=max_tokens, timeout=timeout,
            detector_config=detector_config, label=f"{name}-{effort}",
            system_suffix=instruction_set.suffix(),
        )
        payload["instructions"] = list(instruction_set.names)
        payload["detector"] = detector_config.__dict__
        json_path, md_path = reasoning_live.save_payload(
            payload, f"{name}_baseline", directory)
        reasoning_live.save_traces_from_payload(payload["results"], directory)
        summary = payload["summary"]
        print(f"{name} {effort}: acc={summary['accuracy']} loop={summary['loop_rate']} "
              f"mean_s={summary['mean_seconds']} p95_s={summary['p95_seconds']} "
              f"reasoning={summary['mean_reasoning_tokens']} redundant={summary['mean_redundant_token_ratio']}")
        print(f"saved {json_path}")
        saved.append(str(json_path))
    return {"ok": True, "json": saved}


def run_reasoning_agent(
    *,
    backend: str,
    effort: str,
    out_dir: Path | None,
    timeout: float | None,
) -> dict[str, Any]:
    directory = _reasoning_out_dir(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    settings = load_settings()
    saved: list[str] = []
    for name in _backend_names(backend):
        spec = settings.backends[name]
        if effort not in spec.efforts:
            raise UnsupportedFeature(f"backend {name} supports only {spec.efforts}")
        result = reasoning_agent.run_agent_case(
            backend=name,
            model=spec.model,
            variant=effort,
            timeout=float(timeout or 600.0),
        )
        payload = {"meta": {"backend": name, "model": spec.model, "effort": effort}, "result": result}
        json_path, md_path = reasoning_live.save_payload(payload, f"{name}_agent", directory)
        print(f"{name} agent: ok={result['ok']} ratio={result['ratio_ok']} tests={result['tests_ok']} "
              f"seconds={result['seconds']} loop={result['report']['loop_types']}")
        saved.append(str(json_path))
    return {"ok": True, "json": saved}


def run_reasoning_benchmark(
    *,
    suite: str,
    trace_path: str | None = None,
    backend: str = "lmstudio",
    effort: str = "high",
    runs: int = 1,
    quick: bool = False,
    sweep: str | None = None,
    out_dir: Path | None = None,
    limit: int | None = None,
    max_tokens: int = 2400,
    timeout: float | None = None,
    instructions: str = "none",
    sampling_configs: list[str] | None = None,
) -> dict[str, Any]:
    if suite == "reasoning-detector":
        return run_reasoning_detector(trace_path=trace_path, out_dir=out_dir)
    if suite == "reasoning-efficiency":
        return run_reasoning_efficiency(
            backend=backend, effort=effort, runs=runs, quick=quick, sweep=sweep,
            out_dir=out_dir, limit=limit, max_tokens=max_tokens, timeout=timeout,
            instructions=instructions, sampling_configs=sampling_configs,
        )
    if suite == "reasoning-agent":
        return run_reasoning_agent(
            backend=backend, effort=effort, out_dir=out_dir, timeout=timeout,
        )
    raise UnsupportedFeature(f"unknown reasoning suite {suite!r}")


# Fixed smoke subset of the final set. Tuning must use quality-dev instead.
QUALITY_QUICK_IDS = (
    "easy-average-speed", "easy-recurrence", "nested-loops", "predict-output",
    "implement-clamp", "dijkstra", "interval-scheduling", "bayes-test",
    "circuit-node", "recurrence-complexity",
)


def run_benchmark(
    client: LocalLLMClient,
    *,
    quick: bool = False,
    suite: str | None = None,
    runs: int = 1,
    detailed: bool = False,
    out_dir: Path | None = None,
    effort: str | None = None,
) -> dict[str, Any]:
    results: list[CaseResult] = []
    performance: dict[str, Any] | None = None
    started = time.monotonic()
    if quick and not suite:
        results += run_suite(client, "coding", limit=2, effort=effort)
        results += run_suite(client, "math", limit=3, effort=effort)
        results += run_suite(client, "vision", limit=2, effort=effort)
        for effort in ("off", "high"):
            results += run_suite(client, "math", effort=effort, limit=2)
    elif suite in ("quality", "quality-dev"):
        selected = QUALITY_QUICK_IDS if quick and suite == "quality" else None
        results += run_suite(client, suite, runs=runs, effort=effort, ids=selected)
    elif suite in ("parallel", "performance"):
        performance = run_parallel(
            client,
            efforts=("off", "high") if detailed else ("high",),
            parallel=(1, 2, 3, 4),
            detailed=detailed,
        )
    elif suite == "effort":
        for effort in ("off", "high"):
            results += run_suite(client, "math", effort=effort, runs=runs)
    elif suite:
        results += run_suite(client, suite, runs=runs, effort=effort)
    payload: dict[str, Any] = {
        "meta": _meta(client, effort),
        "summary": _summary(results),
        "results": [asdict(result) for result in results],
        "performance": performance,
        "duration_s": round(time.monotonic() - started, 1),
    }
    if suite in SUITE_CASES:
        path = BENCH / SUITE_CASES[suite]
        manifest_path = path.parent / "manifest.json"
        manifest = {}
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text())
            except (OSError, ValueError):
                manifest = {}
        payload["case_set"] = {
            "suite": suite,
            "version": manifest.get("version"),
            "path": str(path.relative_to(REPO)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "n": len(_load_cases(suite)),
            "quick_ids": list(QUALITY_QUICK_IDS) if quick and suite == "quality" else None,
        }
    json_path, md_path = _save(payload, out_dir or BENCH / "results")
    print(f"saved {json_path}")
    for key, value in payload["summary"].items():
        print(f"{key}: acc={value['accuracy']} fmt={value['format_rate']} "
              f"t={value['mean_seconds']}s out={value['mean_output_tokens']} ry={value['mean_reasoning_tokens']}")
    if performance:
        for row in performance["parallel"]:
            print(f"{row['effort']} parallel={row['parallel']} wall={row['wall_s']}s agg={row['aggregate_tps']} tok/s")
        for gpu, value in performance["peak_vram"].items():
            print(f"GPU{gpu} peak={value['used_max']}MiB min_free={value['min_free']}MiB")
        if performance.get("peak_total_vram"):
            total = performance["peak_total_vram"]
            print(f"same-time total peak={total['used_mb']}MiB at {total['at_s']}s {total['per_gpu']}")
    print(f"total {payload['duration_s']}s")
    return {"ok": True, "json": str(json_path), "md": str(md_path), "summary": payload["summary"]}
