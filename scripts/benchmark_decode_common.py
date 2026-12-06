#!/usr/bin/env python3
"""Same-run prefill/decode comparison for counting and prose outputs."""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path

from local_llm import LocalLLMClient
from local_llm.config import load_settings

ROOT = Path(__file__).resolve().parents[1]
FILLER = "The inspection log records a routine result for station seven. "
TASKS = {
    "counting": "\n\nCount from 1 to 400. Output only the numbers separated by commas, no explanation.",
    "prose": "\n\nWrite a detailed 400-word description of a lighthouse in a storm. "
             "Do not use lists or headings.",
}
MAX_TOKENS = {"counting": 512, "prose": 700}
DEFAULT_LENGTHS = (1000, 4000, 16000, 64000, 128000, 256000)


def gpu_snapshot() -> dict:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    )
    gpus = {}
    for line in out.strip().splitlines():
        index, used, free = (int(x.strip()) for x in line.split(","))
        gpus[index] = {"used": used, "free": free}
    return gpus


def host_used_gib() -> float:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        info[key] = int(value.strip().split()[0])
    return round((info["MemTotal"] - info["MemAvailable"]) / 1024 / 1024, 2)


def measure(backend: str, mode: str, lengths: tuple[int, ...]) -> list[dict]:
    settings = replace(load_settings(), default_effort="off")
    client = LocalLLMClient(settings=settings, backend=backend)
    task = TASKS[mode]
    rows = []
    for target in lengths:
        reps = max(1, int(target * 3.5) // len(FILLER))
        prompt = FILLER * reps + task
        samples: list[dict] = []
        stop = threading.Event()

        def sampler() -> None:
            while not stop.is_set():
                try:
                    samples.append({"gpus": gpu_snapshot(), "host": host_used_gib()})
                except Exception:
                    pass
                time.sleep(0.5)

        thread = threading.Thread(target=sampler, daemon=True)
        thread.start()
        started = time.monotonic()
        result = None
        try:
            for event in client.stream(prompt, effort="off", max_tokens=MAX_TOKENS[mode], temperature=0.0):
                if event.kind == "done":
                    result = event.result
        finally:
            stop.set()
            thread.join(timeout=2)
        total = time.monotonic() - started
        if result is None:
            rows.append({"target": target, "error": "no result"})
            continue
        prompt_tokens = result.usage.prompt_tokens or 0
        completion = result.usage.completion_tokens or 0
        ttft = result.ttft_s
        prefill = prompt_tokens / ttft if ttft and ttft > 0 else None
        decode = (completion - 1) / (total - ttft) if ttft is not None and total > ttft and completion > 1 else None
        peak: dict[str, int] = {}
        host_peak = 0.0
        for sample in samples:
            host_peak = max(host_peak, sample["host"])
            for index, info in sample["gpus"].items():
                peak[str(index)] = max(peak.get(str(index), 0), info["used"])
        rows.append({
            "target": target,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion,
            "ttft_s": round(ttft, 3) if ttft is not None else None,
            "total_s": round(total, 3),
            "prefill_tps": round(prefill, 1) if prefill else None,
            "decode_tps": round(decode, 1) if decode else None,
            "peak_vram_mib": peak,
            "peak_host_gib": host_peak,
            "finish_reason": result.finish_reason,
        })
        print(backend, mode, rows[-1], flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=sorted(TASKS), default="counting")
    parser.add_argument("--backends", default="lmstudio,yasakani")
    parser.add_argument("--lengths", default=",".join(str(x) for x in DEFAULT_LENGTHS))
    parser.add_argument("--out", type=Path,
                        default=ROOT / "benchmarks" / "results" / "20261206_decode_common.json")
    args = parser.parse_args()
    lengths = tuple(int(x) for x in args.lengths.split(","))
    payload = {
        "meta": {
            "date": "2026-12-06",
            "effort": "off",
            "temperature": 0.0,
            "max_tokens": MAX_TOKENS[args.mode],
            "mode": args.mode,
            "task": TASKS[args.mode].strip(),
            "note": "Same run for both backends. finish_reason=length means fixed-length; stop means natural end.",
        },
    }
    for backend in args.backends.split(","):
        payload[backend] = measure(backend, args.mode, lengths)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
