"""Short quality benchmarks and parallel/performance measurements."""
from __future__ import annotations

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
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from .client import LocalLLMClient
from .config import SAMPLING
from .models import AskResult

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


def _load_cases(suite: str) -> list[dict[str, Any]]:
    return json.loads((BENCH / suite / "cases.json").read_text())


def _answers(text: str) -> list[float]:
    return [float(value) for value in re.findall(r"ANSWER:\s*([-+]?\d+(?:\.\d+)?)", text, re.I)]


def _last_number(text: str) -> float | None:
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
    return float(numbers[-1]) if numbers else None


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


def _judge(client: LocalLLMClient, case: dict[str, Any], effort: str, run: int, suite: str) -> CaseResult:
    image = case.get("image")
    result: AskResult = client.ask(
        case["prompt"],
        effort=effort,
        images=[BENCH / "fixtures" / image] if image else None,
        max_tokens=4096,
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
    elif "expect_all" in case:
        lowered = text.lower()
        missing = [needle for needle in case["expect_all"] if needle.lower() not in lowered]
        ok = not missing
        detail = f"missing: {missing}" if missing else "all expected tokens found"
    elif "answer" in case:
        ok, detail = _answer_ok(case, text)
        format_ok = bool(_answers(text)) or text.rstrip().endswith("ANSWER:")
    return CaseResult(
        suite=suite,
        case=case["id"],
        effort=effort,
        run=run,
        ok=ok,
        format_ok=format_ok,
        repetition=_repetition(combined),
        hit_max=result.finish_reason == "length",
        has_answer=bool(text.strip()),
        seconds=round(result.total_s, 2),
        prompt_tokens=result.usage.prompt_tokens,
        output_tokens=result.usage.completion_tokens,
        reasoning_tokens=result.usage.reasoning_tokens,
        detail=detail,
        sandbox=sandbox,
    )


def run_suite(
    client: LocalLLMClient,
    suite: str,
    *,
    effort: str | None = None,
    runs: int = 1,
    limit: int | None = None,
) -> list[CaseResult]:
    cases = _load_cases(suite)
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


def _meta(client: LocalLLMClient) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": client.settings.model,
        "base_url": client.settings.base_url,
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
        }
    return summary


def _save(payload: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"bench-{stamp}.json"
    md_path = out_dir / f"bench-{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    lines = ["# Local LLM benchmark", "", f"- {payload['meta']['timestamp']}", f"- model: {payload['meta']['model']}", ""]
    summary = payload.get("summary") or {}
    if summary:
        lines += ["| suite:effort | n | accuracy | format | sec | out tok | reasoning tok |", "|---|---|---|---|---|---|---|"]
        for key, value in summary.items():
            lines.append(f"| {key} | {value['n']} | {value['accuracy']} | {value['format_rate']} | "
                         f"{value['mean_seconds']} | {value['mean_output_tokens']} | {value['mean_reasoning_tokens']} |")
    performance = payload.get("performance")
    if performance:
        lines += ["", "| effort | parallel | wall s | aggregate tok/s |", "|---|---|---|---|"]
        for row in performance["parallel"]:
            lines.append(f"| {row['effort']} | {row['parallel']} | {row['wall_s']} | {row['aggregate_tps']} |")
    md_path.write_text("\n".join(lines) + "\n")
    return json_path, md_path


def run_benchmark(
    client: LocalLLMClient,
    *,
    quick: bool = False,
    suite: str | None = None,
    runs: int = 1,
    detailed: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    results: list[CaseResult] = []
    performance: dict[str, Any] | None = None
    started = time.monotonic()
    if quick:
        results += run_suite(client, "coding", limit=2)
        results += run_suite(client, "math", limit=3)
        results += run_suite(client, "vision", limit=2)
        for effort in ("off", "high"):
            results += run_suite(client, "math", effort=effort, limit=2)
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
        results += run_suite(client, suite, runs=runs)
    payload = {
        "meta": _meta(client),
        "summary": _summary(results),
        "results": [asdict(result) for result in results],
        "performance": performance,
        "duration_s": round(time.monotonic() - started, 1),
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
