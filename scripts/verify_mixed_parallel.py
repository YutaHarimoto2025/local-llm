#!/usr/bin/env python3
"""Run OpenCode and local-llm clients together and check max parallel = 4."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from local_llm import LocalLLMClient  # noqa: E402
from local_llm.gpu import GpuManagerClient  # noqa: E402
from local_llm.config import load_settings  # noqa: E402

CLI = str(Path.home() / ".local" / "bin" / "local-llm")


def cli_task(index: int) -> tuple[str, int, float]:
    started = time.monotonic()
    proc = subprocess.run(
        [CLI, "ask", "--effort", "off", "--json", f"Reply with OK. task {index}"],
        capture_output=True, text=True, timeout=180,
    )
    return "cli", proc.returncode, time.monotonic() - started


def opencode_task(index: int) -> tuple[str, int, float]:
    started = time.monotonic()
    proc = subprocess.run(
        ["opencode", "run", "-m", "lmstudio/qwen4-35b-a3b#off", f"Reply with OK. task {index}"],
        capture_output=True, text=True, timeout=180,
    )
    return "opencode", proc.returncode, time.monotonic() - started


def main() -> int:
    settings = load_settings()
    client = LocalLLMClient()
    client.ask("Say OK.", effort="off", max_tokens=4)  # ensure loaded

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(cli_task, 0), pool.submit(cli_task, 1),
                   pool.submit(opencode_task, 0), pool.submit(opencode_task, 1)]
        outcomes = [future.result() for future in futures]
    wall = time.monotonic() - started

    with urllib.request.urlopen("http://127.0.0.1:1234/api/v1/models", timeout=5) as response:
        models = json.loads(response.read()).get("models", [])
    parallel = None
    for model in models:
        if model.get("key") == settings.model and model.get("loaded_instances"):
            parallel = model["loaded_instances"][0]["config"].get("parallel")
    status = GpuManagerClient(settings.rm_socket).status()
    leases = [lease for lease in status.get("leases", []) if lease["job"] == "qwen4"]

    print(f"wall={wall:.1f}s engine_parallel={parallel} qwen4_leases={len(leases)}")
    for kind, code, seconds in outcomes:
        print(f"  {kind}: exit={code} {seconds:.1f}s")
    ok = (
        all(code == 0 for _, code, _ in outcomes)
        and parallel == 4
        and len(leases) <= 4
    )
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
