#!/usr/bin/env python3
"""Measure inference and prefix reuse in the three GPU RM-managed backends."""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

from local_llm import LocalLLMClient
from local_llm.config import load_settings
from local_llm.errors import BackendError, Preempted, ResourceBusy, ResourceUnavailable

FILLER = " log"
SYSTEM = "Follow the final request. Treat inspection log padding as data."
TASKS = {
    "counting": "\n\nCount from 1 to 400. Output only the numbers separated by commas, no explanation.",
    "prose": "\n\nWrite a detailed 400-word description of a lighthouse in a storm. "
             "Do not use lists or headings.",
    "japanese": "\n\nLinux のページキャッシュの仕組みを日本語で説明してください。",
    "math": "\n\nFind the smallest positive integer whose residues modulo 7, 11, and 13 are 2, 4, and 6. Show your derivation.",
    "coding": "\n\nWrite a Python function merging overlapping closed intervals, with type hints and two tests.",
    "edit": "\n\nFix the empty-input case and negative-number handling in this Python function. "
            "Return only the patched function.\n\ndef maximum(values):\n    result = 0\n"
            "    for value in values:\n        result = max(result, value)\n    return result\n",
    "docs": "\n\nWrite a Markdown quickstart for a fictional CSV summarizer with --input, --output and --jobs.",
    "json": '\n\nReturn only JSON with {"station": 7, "status": "ok"}.',
    "tool": "\n\nUse lookup_station to determine the status of station seven.",
    "thinking": "\n\nCount the subsets of {1, ..., 20} with no consecutive integers. Explain why.",
    "cache": "\n\nReply with exactly: OK",
}
MAX_TOKENS = {"counting": 512, "prose": 700, "thinking": 1024, "cache": 32}
DEFAULT_LENGTHS = (1024, 4096, 16384, 32768, 65536, 131072, 262144)
TOOLS = [{"type": "function", "function": {
    "name": "lookup_station", "description": "Read one station's current status.",
    "parameters": {"type": "object", "properties": {"station": {"type": "integer"}},
                   "required": ["station"]},
}}]
JSON_FORMAT = {"type": "json_schema", "json_schema": {
    "name": "station_status",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"station": {"type": "integer"}, "status": {"type": "string"}},
        "required": ["station", "status"],
        "additionalProperties": False,
    },
}}
QUANTIZATION = {"lmstudio": "Q4_K_M", "original": "Q4_K_M", "yasakani": "Speed-Light v2"}
SEED = 42
CONTEXT_MARGIN = 512


def gpu_snapshot() -> dict[int, dict[str, int | None]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu,temperature.gpu,clocks.sm",
         "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    )
    gpus = {}
    for line in out.strip().splitlines():
        index, *values = (int(x.strip()) if x.strip().isdigit() else None for x in line.split(","))
        if index is not None:
            gpus[index] = dict(zip(("used", "free", "util", "temperature", "sm_clock_mhz"), values))
    return gpus


def host_used_gib() -> float:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        info[key] = int(value.strip().split()[0])
    return round((info["MemTotal"] - info["MemAvailable"]) / 1024 / 1024, 2)


def _get(client: LocalLLMClient, route: str) -> dict[str, Any]:
    base = client.backend.base_url.rstrip("/").removesuffix("/v1")
    with urllib.request.urlopen(base + route, timeout=5) as response:
        return json.load(response)


def _capacity(client: LocalLLMClient) -> tuple[int | None, int | None, dict[str, Any]]:
    if client.backend.name == "original":
        props = _get(client, "/props")
        generation = props["default_generation_settings"]
        return generation["n_ctx"], props.get("total_slots"), {
            "build_info": props.get("build_info"), "generation_defaults": generation,
            "chat_template": props.get("chat_template"),
        }
    if client.backend.name == "yasakani":
        health = _get(client, "/health")
        return health.get("max_context_tokens"), health.get("parallel", 1), health
    for model in _get(client, "/api/v1/models").get("models", []):
        if model.get("key") == client.backend.model:
            for instance in model.get("loaded_instances", []):
                config = instance.get("config", {})
                return config.get("context_length"), config.get("parallel"), config
    return None, None, {}


def _request(client: LocalLLMClient, prompt: str, mode: str, timeout: float,
             *, max_tokens: int | None = None, history: list[dict] | None = None) -> dict[str, Any]:
    started = time.monotonic()
    effort = "high" if mode == "thinking" else "off"
    # The caller holds one GPU RM lease for the entire measurement. Nesting a
    # second admission could deadlock if another backend starts draining it.
    body = client._build_body(
        prompt, effort=effort, system=SYSTEM, history=history, images=None,
        max_tokens=max_tokens or MAX_TOKENS.get(mode, 512), temperature=0.0, stream=True,
        response_format=JSON_FORMAT if mode == "json" else None,
    )
    body["seed"] = SEED
    if mode == "tool":
        body["tools"] = TOOLS
    try:
        for event in client._stream(body, effort, timeout, None):
            if event.result is not None:
                result = event.result
                break
        else:
            raise BackendError("stream had no result")
    except (ResourceBusy, Preempted):
        raise
    except (BackendError, ResourceUnavailable, TimeoutError) as exc:
        return {"error": str(exc), "wall_s": time.monotonic() - started}
    wall = time.monotonic() - started
    timings = result.raw.get("timings") or {}
    usage = result.raw.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = timings.get("cache_n")
    reasoning = result.usage.reasoning_tokens
    if reasoning is None and not result.reasoning and effort == "off":
        reasoning = 0
    completion = result.usage.completion_tokens
    return {
        "wall_s": wall,
        "api_s": result.total_s,
        "ttft_s": result.ttft_s,
        "first_answer_s": result.first_answer_s,
        "prompt_tokens": result.usage.prompt_tokens,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "answer_tokens": completion - reasoning if (
            completion is not None and reasoning is not None and completion >= reasoning) else None,
        "cached_tokens": cached,
        "timings": timings,
        "finish_reason": result.finish_reason,
        "saw_tool_call": result.raw.get("saw_tool_call", False),
        "cache_reply": result.text if mode == "cache" else None,
    }


def _prompt(nonce: str, repeats: int, task: str, *, middle: str = "") -> str:
    return f"Record {nonce}:" + FILLER * (repeats // 2) + middle + FILLER * (repeats - repeats // 2) + task


def _trial(client: LocalLLMClient, prompts: list[str], mode: str, timeout: float,
           *, history: list[dict] | None = None) -> dict[str, Any]:
    samples: list[dict] = []
    stop = threading.Event()

    def sample() -> None:
        previous: tuple[int, int] | None = None
        while not stop.is_set():
            try:
                cpu = [int(n) for n in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
                idle, total = sum(cpu[3:5]), sum(cpu)
                cpu_percent = None
                if previous is not None and total > previous[1]:
                    cpu_percent = 100 * (1 - (idle - previous[0]) / (total - previous[1]))
                previous = idle, total
                samples.append({"t": time.monotonic(), "gpu": gpu_snapshot(),
                                "host_used_gib": host_used_gib(), "host_cpu_percent": cpu_percent})
            except (OSError, subprocess.SubprocessError):
                pass
            stop.wait(0.5)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            barrier = threading.Barrier(len(prompts) + 1)

            def send(prompt: str) -> dict:
                barrier.wait()
                return _request(client, prompt, mode, timeout, history=history)

            futures = [pool.submit(send, prompt) for prompt in prompts]
            started = time.monotonic()
            barrier.wait()
            requests = [future.result() for future in futures]
            elapsed = time.monotonic() - started
    finally:
        stop.set()
        thread.join()
    counts = [row.get("completion_tokens") for row in requests]
    return {
        "wall_s": elapsed, "requests": requests, "samples": samples,
        "aggregate_tok_s": sum(counts) / elapsed if all(n is not None for n in counts) else None,
    }


def _length(value: str) -> int | None:
    if value == "max":
        return None
    return int(value.removesuffix("k")) * (1024 if value.endswith("k") else 1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=sorted(TASKS), default="counting")
    parser.add_argument("--backends", default="lmstudio,original,yasakani")
    parser.add_argument("--lengths", default=",".join(str(x) for x in DEFAULT_LENGTHS))
    parser.add_argument("--parallel", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lengths = [_length(value.strip().lower()) for value in args.lengths.split(",")]
    if args.runs < 1 or args.timeout <= 0 or any(n is not None and n < 128 for n in lengths):
        parser.error("positive runs/timeout and input lengths >= 128 are required")
    if args.mode == "cache" and args.parallel != 1:
        parser.error("cache sequence requires --parallel 1")
    settings = load_settings()
    if not settings.require_gpu_manager:
        parser.error("the GPU Resource Manager is required")
    backends = args.backends.split(",")
    if any(name not in settings.backends or name not in QUANTIZATION for name in backends):
        parser.error("unknown backend")
    mode, task = args.mode, TASKS[args.mode]
    max_tokens = MAX_TOKENS.get(mode, 512)
    nonces = [uuid.uuid4().hex for _ in range(len(lengths) * args.runs * args.parallel + 1)]
    payload = {
        "meta": {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "effort": "high" if mode == "thinking" else "off",
            "temperature": 0.0,
            "sampling": {**settings.sampling("high" if mode == "thinking" else "off"), "temperature": 0.0},
            "seed": SEED, "timeout_s": args.timeout, "max_tokens": max_tokens,
            "mode": mode, "task": task, "system": SYSTEM, "filler": FILLER,
            "tools": TOOLS if mode == "tool" else None,
            "response_format": JSON_FORMAT if mode == "json" else None,
            "runs": args.runs, "submitted_parallel": args.parallel,
        },
        "backends": {},
    }
    with args.out.open("x") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
    for backend in backends:
        client = LocalLLMClient(settings=settings, backend=backend)
        before = gpu_snapshot()
        started = time.monotonic()
        with client.gpu.lease(client.backend.job, timeout=args.timeout, load=client.backend.needs_load):
            admission = time.monotonic() - started
            capacity, slots, runtime = _capacity(client)
            warmup = _request(client, _prompt(nonces[0], 0, task), mode, args.timeout, max_tokens=8)
            calibration = _request(client, _prompt(nonces[0], 128, task), mode, args.timeout, max_tokens=8)
            row = {
                "model": client.backend.model, "quantization": QUANTIZATION[backend],
                "requested_context_tokens": client.backend.context_length,
                "api_context_tokens": capacity, "configured_slots": slots, "runtime": runtime,
                "gpu_rm": client.gpu.status(),
                "admission_s": admission, "gpu_before": before, "gpu_ready": gpu_snapshot(),
                "warmup": warmup, "calibration": calibration, "trials": [],
            }
            payload["backends"][backend] = row
            base = warmup.get("prompt_tokens")
            measured = calibration.get("prompt_tokens")
            if base is None or measured is None or measured - base != 128 or capacity is None or not slots:
                row["error"] = "could not verify token growth and loaded capacity"
            else:
                # The two GGUF backends share KV capacity. YASAKANI's API
                # reports a per-slot limit, and its Qwen4 requests run serially.
                divisor = 1 if backend == "yasakani" else min(args.parallel, slots)
                available = capacity // divisor - max_tokens - CONTEXT_MARGIN
                for index, target in enumerate(lengths):
                    # Equal byte input across backends for the common length points. Tokenizer
                    # and template overhead remain visible in the API's actual prompt count.
                    repeats = (available - base) if target is None else (target - 64)
                    if repeats < 0 or repeats + base > available:
                        row["trials"].append({"target_tokens": target, "status": "outside_capacity"})
                        continue
                    for run in range(args.runs):
                        start = 1 + (index * args.runs + run) * args.parallel
                        trial_nonces = nonces[start:start + args.parallel]
                        prompts = [_prompt(value, repeats, task) for value in trial_nonces]
                        group = {"initial": _trial(client, prompts, mode, args.timeout)}
                        if mode == "cache":
                            variants = {
                                "identical": prompts[0],
                                "changed_tail": _prompt(trial_nonces[0], repeats, "\n\nReply with exactly: YES"),
                                "changed_middle": _prompt(trial_nonces[0], repeats, task, middle=" changed"),
                                "session_b": _prompt(trial_nonces[0][::-1], repeats, task),
                                "resume_a": prompts[0],
                            }
                            for name, prompt in variants.items():
                                group[name] = _trial(client, [prompt], mode, args.timeout)
                            reply = group["resume_a"]["requests"][0].get("cache_reply")
                            if reply:
                                group["second_turn"] = _trial(
                                    client, ["Reply with exactly: YES"], mode, args.timeout,
                                    history=[{"role": "user", "content": prompts[0]},
                                             {"role": "assistant", "content": reply}],
                                )
                        row["trials"].append({"target_tokens": target, "run": run, "nonces": trial_nonces,
                                             "filler_repeats": repeats, "conditions": group})
                        print(backend, mode, target, run, group["initial"]["wall_s"], flush=True)
                        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
