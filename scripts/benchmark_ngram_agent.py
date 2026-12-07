#!/usr/bin/env python3
"""Compare feat.hari with and without ngram-mod on Agent-like tasks.

This holds a GPU RM lease, starts llama-server itself, and measures TTFT,
prefix cache, parallel throughput, cancellation and task completion time.
Quality validation is done by executing generated code or parsing JSON/XML.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_original_spec as base  # noqa: E402

from local_llm.benchmark import _extract_code, _run_code  # noqa: E402
from local_llm.config import load_settings  # noqa: E402
from local_llm.gpu import GpuManagerClient  # noqa: E402

URL = base.URL
TASKS = {
    "code_edit": {
        "kind": "code", "entry": "maximum",
        "prompt": "Fix this Python function so maximum([]) returns 0 and negative values are handled correctly. "
                  "Output only code, no markdown fences.\n\ndef maximum(values):\n    result = 0\n"
                  "    for value in values:\n        result = max(result, value)\n    return result\n",
        "tests": "assert maximum([]) == 0\nassert maximum([-5, -2]) == -2\nassert maximum([3, 1, 4]) == 4",
    },
    "refactor": {
        "kind": "code", "entry": "summarize",
        "prompt": "Refactor this Python function without changing its behavior. Output only code, no markdown fences.\n\n"
                  "def summarize(rows):\n    total = 0\n    count = 0\n    for row in rows:\n        total += row\n"
                  "        count += 1\n    if count == 0:\n        return 0\n    return total / count\n",
        "tests": "assert summarize([2,4,6]) == 4\nassert summarize([]) == 0\nassert summarize([1,2]) == 1.5",
    },
    "code_similar": {
        "kind": "code", "entry": "parse_range",
        "prompt": "Write parse_range(text) with the same behavior as parse_interval: it accepts 'A-B' and returns "
                  "(int(A), int(B)); it raises ValueError on malformed input. Output only code, no markdown fences.\n\n"
                  "def parse_interval(text):\n    a, b = text.split('-')\n    return int(a), int(b)\n",
        "tests": "assert parse_range('1-3') == (1,3)\nassert parse_range('10-2') == (10,2)\n"
                 "try:\n    parse_range('bad')\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError()",
    },
    "json": {
        "kind": "json",
        "prompt": "Return only JSON, no fences, with keys host (string 'gpu0'), port (integer 8080), "
                  "enabled (boolean true), and tags (array ['fast','local']).",
        "json_keys": {"host": "gpu0", "port": 8080, "enabled": True, "tags": ["fast", "local"]},
    },
    "xml": {
        "kind": "xml",
        "prompt": "Return only XML, no fences, with a root <config>, attributes id='gpu0', and child elements "
                  "<port>8080</port> and <enabled>true</enabled>.",
        "xml_root": "config",
    },
    "tool_call": {
        "kind": "tool",
        "prompt": "Use lookup_station to determine the status of station seven, then answer with the status word.",
        "expected": "operational",
    },
}


def _stream(prompt: str, max_tokens: int) -> dict:
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none",
        "stream": True, "stream_options": {"include_usage": True},
    }).encode()
    request = urllib.request.Request(URL + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    started = time.monotonic()
    first = None
    text = []
    usage = {}
    timings = {}
    with urllib.request.urlopen(request, timeout=600) as response:
        for raw in response:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            data = json.loads(chunk)
            if data.get("usage"):
                usage = data["usage"]
            if data.get("timings"):
                timings = data["timings"]
            for choice in data.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first is None:
                        first = time.monotonic() - started
                    text.append(piece)
    return {
        "ttft_s": round(first, 3) if first is not None else None,
        "wall_s": round(time.monotonic() - started, 3),
        "usage": usage, "timings": timings, "text": "".join(text),
    }


def _post(prompt: str, max_tokens: int) -> dict:
    return base._post(prompt, max_tokens)


def _vram_sampler(stop: threading.Event, samples: list[dict]) -> None:
    while not stop.is_set():
        try:
            state = base._vram()
            if state:
                samples.append({"t": time.monotonic(), "gpus": state})
        except Exception:
            pass
        time.sleep(0.5)


def _peak_vram(samples: list[dict]) -> dict:
    peak: dict[int, int] = {}
    for sample in samples:
        for line in sample["gpus"]:
            index, used, _ = (int(part.split()[0]) for part in line.split(","))
            peak[index] = max(peak.get(index, 0), used)
    return {str(k): v for k, v in sorted(peak.items())}


def _validate(task: str, spec: dict, text: str) -> tuple[bool, str]:
    if spec["kind"] == "code":
        ok, detail, _ = _run_code(_extract_code(text, spec["entry"]), spec["tests"])
        return ok, detail[:160]
    if spec["kind"] == "json":
        try:
            payload = json.loads(text.strip().strip("`").removeprefix("json").strip())
            ok = all(payload.get(k) == v for k, v in spec["json_keys"].items())
            return ok, json.dumps(payload, ensure_ascii=False)[:160]
        except (ValueError, AttributeError) as exc:
            return False, str(exc)[:160]
    if spec["kind"] == "xml":
        import xml.etree.ElementTree as ET
        try:
            root = ET.fromstring(text.strip().strip("`").replace("xml", "", 1).strip())
            ok = root.tag == spec["xml_root"] and root.get("id") == "gpu0"
            return ok, ET.tostring(root, encoding="unicode")[:160]
        except ET.ParseError as exc:
            return False, str(exc)[:160]
    if spec["kind"] == "tool":
        return spec["expected"].lower() in text.lower(), text[:160]
    return bool(text.strip()), text[:160]


def _tool_task(task: str) -> dict:
    tools = [{"type": "function", "function": {
        "name": "lookup_station", "description": "Read one station's current status.",
        "parameters": {"type": "object", "properties": {"station": {"type": "integer"}},
                       "required": ["station"]},
    }}]
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": TASKS[task]["prompt"]}],
        "tools": tools, "tool_choice": "auto", "max_tokens": 256,
        "temperature": 0, "reasoning_effort": "none",
    }
    started = time.monotonic()
    request = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        first = json.loads(response.read())
    message = first["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        return {"ok": False, "wall_s": round(time.monotonic() - started, 3),
                "detail": "no tool call", "turns": 1}
    call = calls[0]
    body["messages"] += [
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": call["id"], "content": "station 7 status: operational"},
    ]
    request = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        second = json.loads(response.read())
    text = (second["choices"][0]["message"].get("content") or "")
    return {"ok": "operational" in text.lower(), "wall_s": round(time.monotonic() - started, 3),
            "detail": text[:160], "turns": 2,
            "completion_tokens": (first.get("usage", {}).get("completion_tokens", 0)
                                  + second.get("usage", {}).get("completion_tokens", 0))}


def _run_tasks() -> list[dict]:
    rows = []
    for name, spec in TASKS.items():
        if spec["kind"] == "tool":
            result = _tool_task(name)
        else:
            started = time.monotonic()
            response = _post(spec["prompt"], 512)
            wall = time.monotonic() - started
            text = response["choices"][0]["message"].get("content") or ""
            ok, detail = _validate(name, spec, text)
            result = {"ok": ok, "wall_s": round(wall, 3), "detail": detail,
                      "completion_tokens": response.get("usage", {}).get("completion_tokens"),
                      "timings": response.get("timings", {})}
        result["name"] = name
        rows.append(result)
    return rows


def _prefix() -> dict:
    filler = "The inspection log records routine results for the assembly line. " * 900
    prompt = filler + "\nSummarize in one sentence."
    first = _post(prompt, 32)
    second = _post(prompt, 32)
    return {
        "first_wall_s": first["timings"].get("prompt_ms", 0) / 1000,
        "second_wall_s": second["timings"].get("prompt_ms", 0) / 1000,
        "first_prompt_n": first["timings"].get("prompt_n"),
        "second_prompt_n": second["timings"].get("prompt_n"),
        "cache_n": second["timings"].get("cache_n"),
    }


DISTINCT_PROMPTS = (
    "Explain why prefix caching reduces time to first token, in about 150 words.",
    "Write a Python function that merges overlapping intervals, with tests.",
    "Summarize the trade-off between context length and parallel slots.",
    "List five failure modes of speculative decoding in local inference.",
)


def _parallel(size: int, distinct: bool = False) -> dict:
    prompt = "Write a 150-word explanation of why prefix caching reduces time to first token."
    prompts = [DISTINCT_PROMPTS[i % len(DISTINCT_PROMPTS)] for i in range(size)] if distinct else [prompt] * size
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=size) as pool:
        futures = [pool.submit(_stream, item, 128) for item in prompts]
        rows = [future.result() for future in futures]
    wall = time.monotonic() - started
    tokens = sum((row["usage"].get("completion_tokens") or 0) for row in rows)
    return {"parallel": size, "distinct": distinct, "wall_s": round(wall, 2),
            "tokens": tokens, "aggregate_tps": round(tokens / wall, 1)}


def _cancel() -> dict:
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Count from 1 to 10000, one number per line."}],
        "max_tokens": 4096, "temperature": 0, "reasoning_effort": "none", "stream": True,
    }).encode()
    request = urllib.request.Request(URL + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    started = time.monotonic()
    try:
        response = urllib.request.urlopen(request, timeout=30)
        for raw in response:
            if raw.startswith(b"data:"):
                response.close()
                break
    except OSError:
        pass
    time.sleep(0.5)
    try:
        with urllib.request.urlopen(URL + "/health", timeout=3) as response:
            health = json.loads(response.read() or b"{}").get("status") == "ok"
    except OSError:
        health = False
    probe = _post("Reply with exactly: ALIVE", 8)
    text = probe["choices"][0]["message"].get("content") or ""
    return {"cancel_s": round(time.monotonic() - started, 2),
            "health": bool(health), "probe_ok": "ALIVE" in text}


def run(spec: str, extra: list[str], out: Path, context: int, parallel: int) -> dict:
    base._kill_servers()
    base.LOG_DIR.mkdir(parents=True, exist_ok=True)
    settings = load_settings()
    gpu = GpuManagerClient(settings.rm_socket)
    log_path = base.LOG_DIR / f"agent-{spec.replace(':', '-')}-{context}-{parallel}.log"
    command = [
        str(base.SERVER), "-m", str(base.MODEL), "-mm", str(base.MMPROJ),
        "-c", str(context), "-np", str(parallel), "-fa", "on", "-kvu",
        "-ctk", "q4_0", "-ctv", "q4_0", "-sm", "layer", "-ts", "0.38,0.62",
        "-ngl", "all", "-b", "1024", "-ub", "256", "-a", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", "8791", "--jinja",
        "--reasoning-format", "deepseek", "--no-webui", "--no-mmproj-offload",
        "--metrics", "--log-file", str(log_path),
    ]
    if spec != "none":
        command += ["--spec-type", spec]
    command += extra
    with gpu.lease(job="qwen4-original", timeout=600, load=False):
        log = log_path.open("ab")
        proc = base.subprocess.Popen(command, stdout=log, stderr=base.subprocess.STDOUT,
                                     stdin=base.subprocess.DEVNULL, start_new_session=True)
        stop = threading.Event()
        samples: list[dict] = []
        sampler = threading.Thread(target=_vram_sampler, args=(stop, samples), daemon=True)
        try:
            base._wait_ready(600)
            sampler.start()
            _post("Reply with exactly: warmup", 8)
            payload = {
                "spec": spec, "spec_args": extra, "context": context,
                "parallel": parallel, "command": command,
                "ttft": _stream("Explain prefix caching in two sentences.", 128),
                "prefix": _prefix(),
                "parallel_rows": [_parallel(size) for size in (1, 2, 4)],
                "parallel_distinct": [_parallel(size, distinct=True) for size in (2, 4)],
                "tasks": _run_tasks(),
                "cancel": _cancel(),
            }
            stop.set()
            sampler.join(timeout=3)
            payload["peak_vram_mib"] = _peak_vram(samples)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
            return payload
        finally:
            stop.set()
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except base.subprocess.TimeoutExpired:
                proc.kill()
            log.close()
            base._kill_servers()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", default="none")
    parser.add_argument("--extra", default="")
    parser.add_argument("--server", default="")
    parser.add_argument("--context", type=int, default=393216)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.server:
        base.SERVER = Path(args.server).expanduser()
    payload = run(args.spec, base.shlex.split(args.extra), Path(args.out),
                  args.context, args.parallel)
    print(json.dumps({
        "spec": payload["spec"],
        "ttft": payload["ttft"]["ttft_s"],
        "prefix": payload["prefix"],
        "parallel": payload["parallel_rows"],
        "parallel_distinct": payload.get("parallel_distinct"),
        "tasks": [{k: row[k] for k in ("name", "ok", "wall_s")} for row in payload["tasks"]],
        "cancel": payload["cancel"],
        "peak_vram": payload["peak_vram_mib"],
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
