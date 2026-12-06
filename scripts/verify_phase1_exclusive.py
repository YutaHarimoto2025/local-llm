#!/usr/bin/env python3
"""Phase 1: real-GPU exclusive switching, DRAINING/FIFO, cancellation and preemption.

Run with no other GPU clients. It never reboots or changes CUDA.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from local_llm import LocalLLMClient  # noqa: E402
from local_llm.config import load_settings  # noqa: E402
from local_llm.errors import Cancelled, Preempted  # noqa: E402
from local_llm.gpu import GpuManagerClient  # noqa: E402

RM = GpuManagerClient(load_settings().rm_socket)
RESULTS: list[dict] = []


def record(name: str, ok: bool, detail: object) -> None:
    RESULTS.append({"case": name, "ok": ok, "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + ": " + json.dumps(detail, ensure_ascii=False)[:500], flush=True)


def status() -> dict:
    return RM.status()


def resident() -> list[dict]:
    return [lease for lease in status()["leases"] if lease.get("resident")]


def wait_for(predicate, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if predicate():
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def ask(backend: str, prompt: str, max_tokens: int, out: dict, key: str) -> None:
    started = time.monotonic()
    try:
        result = LocalLLMClient(backend=backend).ask(prompt, effort="off", max_tokens=max_tokens)
        out[key] = {
            "ok": True,
            "chars": len(result.text),
            "finish": result.finish_reason,
            "seconds": round(time.monotonic() - started, 2),
            "start": started,
            "end": time.monotonic(),
        }
    except Exception as exc:  # noqa: BLE001 - a case must report, not abort
        out[key] = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": round(time.monotonic() - started, 2),
            "start": started,
            "end": time.monotonic(),
        }


def case_lm_to_ya() -> None:
    out: dict = {}
    lm1 = threading.Thread(target=ask, args=("lmstudio", "Write a detailed essay about the sea, its history and its biology.", 2000, out, "lm1"))
    lm1.start()
    time.sleep(2)
    ya = threading.Thread(target=ask, args=("yasakani", "Say OK.", 16, out, "ya"))
    ya.start()
    time.sleep(1)
    lm2 = threading.Thread(target=ask, args=("lmstudio", "Say OK.", 16, out, "lm2"))
    lm2.start()
    time.sleep(8)
    snapshot = status()
    queued_ya = any(w["job"] == "qwen4-yasakani" for w in snapshot["waiters"])
    queued_lm = any(w["job"] == "qwen4" for w in snapshot["waiters"])
    draining = any(lease.get("draining") for lease in snapshot["leases"])
    for thread in (lm1, ya, lm2):
        thread.join(300)
    ok = (
        all(out.get(key, {}).get("ok") for key in ("lm1", "ya", "lm2"))
        and queued_ya
        and queued_lm
        and draining
        and out["ya"]["end"] >= out["lm1"]["end"] - 1
        and out["lm2"]["end"] >= out["ya"]["end"] - 1
    )
    record("lm_to_ya_during_inference", ok, {"queued_ya": queued_ya, "queued_lm": queued_lm,
                                             "draining": draining, "results": out})


def case_ya_to_lm() -> None:
    out: dict = {}
    ya1 = threading.Thread(target=ask, args=("yasakani", "Write a detailed paragraph about the sea.", 300, out, "ya1"))
    ya1.start()
    time.sleep(2)
    lm = threading.Thread(target=ask, args=("lmstudio", "Say OK.", 16, out, "lm"))
    lm.start()
    time.sleep(3)
    snapshot = status()
    queued_lm = any(w["job"] == "qwen4" for w in snapshot["waiters"])
    for thread in (ya1, lm):
        thread.join(300)
    ok = (
        out.get("ya1", {}).get("ok") and out.get("lm", {}).get("ok")
        and queued_lm
        and out["lm"]["end"] >= out["ya1"]["end"] - 1
    )
    record("ya_to_lm_during_inference", ok, {"queued_lm": queued_lm, "results": out})


def case_multi_agent() -> None:
    out: dict = {}
    threads = [
        threading.Thread(target=ask, args=("yasakani", "Say OK.", 16, out, f"ya{i}"))
        for i in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(300)
    snapshot = status()
    resident_count = len([l for l in snapshot["leases"] if l.get("resident")])
    ok = all(out.get(f"ya{i}", {}).get("ok") for i in range(3)) and resident_count <= 1
    record("multi_agent_serial_queue", ok, {"resident_count": resident_count, "results": out})


def case_preemption() -> None:
    out: dict = {}
    lm = threading.Thread(target=ask, args=("lmstudio", "Write a detailed essay about the sea, its history and its biology.", 2000, out, "lm"))
    lm.start()
    time.sleep(1)
    started = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "local_llm.gpu_rm.cli", "run", "--job", "gpu-compute",
         "--vram", "2000", "--", "sleep", "5"],
        cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True, text=True, timeout=60,
    )
    compute_ok = proc.returncode == 0
    lm.join(300)
    time.sleep(2)
    out["recovery"] = {}
    ask("lmstudio", "Say OK.", 16, out, "recovery")
    llm_preempted = not out.get("lm", {}).get("ok", True) and "Preempted" in str(out.get("lm", {}).get("error", ""))
    ok = compute_ok and out.get("recovery", {}).get("ok") and llm_preempted
    record("gpu_compute_preemption_and_recovery", ok, {
        "compute_rc": proc.returncode, "compute_stderr": proc.stderr[-300:],
        "compute_seconds": round(time.monotonic() - started, 2),
        "llm_preempted": llm_preempted, "llm": out.get("lm"), "recovery": out.get("recovery"),
    })


def case_cancel() -> None:
    client = LocalLLMClient(backend="lmstudio")
    cancel = threading.Event()
    error = None

    def run() -> None:
        nonlocal error
        try:
            for event in client.stream("Write a long paragraph about the sea.", effort="off",
                                       max_tokens=400, cancel_event=cancel):
                if event.kind in ("text", "reasoning"):
                    cancel.set()
        except Cancelled as exc:
            error = type(exc).__name__
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(120)
    time.sleep(1)
    leases = [l for l in status()["leases"] if not l.get("resident")]
    record("cancel_releases_lease", error == "Cancelled" and not leases,
           {"error": error, "leases": leases})


def case_exception() -> None:
    base = load_settings()
    broken = replace(base.backends["lmstudio"], base_url="http://127.0.0.1:9/v1")
    settings = replace(base, backends={**base.backends, "lmstudio": broken})
    client = LocalLLMClient(settings=settings, backend="lmstudio")
    try:
        client.ask("Say OK.", effort="off", max_tokens=8, timeout=5)
        error = None
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    time.sleep(1)
    leases = [l for l in status()["leases"] if not l.get("resident")]
    record("exception_releases_lease", bool(error) and not leases,
           {"error": error, "leases": leases})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="comma-separated case names")
    args = parser.parse_args()
    cases = {
        "lm_to_ya": case_lm_to_ya,
        "ya_to_lm": case_ya_to_lm,
        "multi_agent": case_multi_agent,
        "cancel": case_cancel,
        "exception": case_exception,
        "preemption": case_preemption,
    }
    selected = args.only.split(",") if args.only else list(cases)
    for name in selected:
        if name not in cases:
            raise SystemExit(f"unknown case: {name}")
        print(f"== Phase 1: {name}", flush=True)
        cases[name]()
    out = ROOT / "benchmarks" / "results" / f"{time.strftime('%Y%m%d')}_phase1_exclusive.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": RESULTS}, ensure_ascii=False, indent=1) + "\n")
    failed = [item for item in RESULTS if not item["ok"]]
    print("result:", "PASS" if not failed else f"FAIL ({len(failed)}/{len(RESULTS)})", flush=True)
    print("log:", out, flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
