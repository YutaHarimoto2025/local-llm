#!/usr/bin/env python3
"""End-to-end check of the one-resident rule on the real GPUs.

Case A: idle switch in both directions (each side unloads the other).
Case B: a long generation keeps its lease; the other backend waits, then runs.

Run it with nothing else using the GPUs. It never reboots and never kills
anything by itself.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from local_llm import LocalLLMClient  # noqa: E402
from local_llm.gpu import GpuManagerClient  # noqa: E402

RM = GpuManagerClient(Path.home() / ".cache" / "gpu-resource-manager" / "rm.sock")
LOG: list[str] = []


def stamp(note: str) -> None:
    status = RM.status()
    gpus = " ".join(
        f"gpu{g['index']}={g['used_mb']}/{g['total_mb']}" for g in status["gpus"]
    )
    leases = [
        f"{l['job']}{'(adopted)' if l['adopted'] else ''}"
        + ("[draining]" if l.get("draining") else "")
        for l in status["leases"]
    ]
    waiters = [w["job"] for w in status["waiters"]]
    line = f"{time.strftime('%H:%M:%S')} {note}: {gpus} leases={leases} waiters={waiters}"
    print(line, flush=True)
    LOG.append(line)


def ask(backend: str, prompt: str, max_tokens: int) -> tuple[dict, float]:
    client = LocalLLMClient(backend=backend)
    started = time.monotonic()
    result = client.ask(prompt, effort="off", max_tokens=max_tokens)
    return (
        {
            "backend": backend,
            "chars": len(result.text),
            "finish": result.finish_reason,
            "tokens": result.usage.completion_tokens,
        },
        time.monotonic() - started,
    )


def idle_switch() -> bool:
    stamp("before lmstudio")
    info, took = ask("lmstudio", "Say OK.", 32)
    stamp("after lmstudio")
    print(f"   lmstudio answer {info} in {took:.1f}s", flush=True)

    info, took = ask("yasakani", "Say OK.", 32)
    stamp("after yasakani")
    print(f"   yasakani answer {info} in {took:.1f}s", flush=True)
    return info["chars"] > 0


def wait_behind() -> bool:
    events: dict[str, float] = {}

    def long_lm() -> None:
        events["lm_start"] = time.monotonic()
        ask("lmstudio", "Write a detailed paragraph about the sea.", 600)
        events["lm_end"] = time.monotonic()

    def later_ya() -> None:
        time.sleep(2.0)
        events["ya_start"] = time.monotonic()
        try:
            ask("yasakani", "Say OK.", 32)
        except Exception as exc:  # noqa: BLE001 - report, do not hide the switch failure
            print(f"   yasakani failed: {type(exc).__name__}: {exc}", flush=True)
        finally:
            events["ya_end"] = time.monotonic()

    first = threading.Thread(target=long_lm)
    second = threading.Thread(target=later_ya)
    first.start()
    second.start()
    time.sleep(6.0)
    stamp("while lmstudio computes")
    first.join()
    second.join()
    if "ya_end" not in events:
        events["ya_end"] = events.get("ya_start", time.monotonic())
    queued = events["ya_start"] + 2.0 < events["lm_end"]
    print(
        f"   lm {events['lm_start']:.1f}-{events['lm_end']:.1f}s, "
        f"ya {events['ya_start']:.1f}-{events['ya_end']:.1f}s, waited={queued}",
        flush=True,
    )
    stamp("after the wait")
    return queued and events["ya_end"] > events["lm_end"]


def main() -> int:
    ok = True
    print("== case A: idle switch", flush=True)
    ok &= idle_switch()
    print("== case B: wait behind a running generation", flush=True)
    ok &= wait_behind()
    print()
    print("result:", "PASS" if ok else "FAIL")
    out = ROOT / "benchmarks" / "results" / f"{time.strftime('%Y%m%d')}_backend_switch.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(LOG) + "\n")
    print("log:", out)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
