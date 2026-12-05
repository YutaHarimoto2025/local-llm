#!/usr/bin/env python3
"""Verify the local LLM environment after a reboot. This script never reboots."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from local_llm import LocalLLMClient, ResourceBusy  # noqa: E402
from local_llm.config import load_settings  # noqa: E402
from local_llm.gpu import GpuManagerClient  # noqa: E402

LMS = shutil.which("lms") or str(Path.home() / ".lmstudio" / "bin" / "lms")
results: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        detail = fn() or ""
        results.append((name, True, str(detail)))
        print(f"PASS {name}: {detail}")
    except Exception as exc:  # noqa: BLE001
        results.append((name, False, str(exc)))
        print(f"FAIL {name}: {exc}")


def autostart() -> str:
    path = Path.home() / ".config" / "autostart" / "lm-studio.desktop"
    text = path.read_text()
    exec_line = next(line for line in text.splitlines() if line.startswith("Exec="))
    binary = Path(exec_line.split("=", 1)[1].split()[0])
    if not binary.exists():
        raise FileNotFoundError(binary)
    return f"{binary.name}"


def api() -> str:
    settings = load_settings()
    with urllib.request.urlopen(settings.base_url.rstrip("/") + "/models", timeout=5) as response:
        data = json.loads(response.read())
    ids = [item["id"] for item in data.get("data", [])]
    if "qwen4-35b-a3b" not in ids:
        raise RuntimeError(f"model missing: {ids}")
    return "qwen4-35b-a3b"


def gpu_manager() -> str:
    status = GpuManagerClient(load_settings().rm_socket).status()
    if len(status.get("gpus", [])) < 2:
        raise RuntimeError(f"gpus={status.get('gpus')}")
    return f"{len(status['gpus'])} GPUs"


def jit_load() -> str:
    subprocess.run([LMS, "unload", "--all"], check=False, capture_output=True, timeout=60)
    client = LocalLLMClient()
    result = client.ask("Reply with OK.", effort="off", max_tokens=16)
    loaded = subprocess.run([LMS, "ps"], check=True, capture_output=True, text=True, timeout=60).stdout
    if "qwen4-35b-a3b" not in loaded:
        raise RuntimeError("model not loaded after request")
    return f"loaded, {result.total_s:.1f}s"


def ttl() -> str:
    settings = json.loads((Path.home() / ".lmstudio" / "settings.json").read_text())
    ttl_value = settings.get("developer", {}).get("jitModelTTL", {})
    if ttl_value.get("ttlSeconds") != 3600:
        raise RuntimeError(f"jitModelTTL={ttl_value}")
    for _ in range(10):
        ps = subprocess.run([LMS, "ps"], check=True, capture_output=True, text=True, timeout=60).stdout
        if "/ 1h" in ps:
            return "3600s"
        time.sleep(0.5)
    raise RuntimeError(f"TTL not reported: {ps[:200]}")


def eviction() -> str:
    config = load_settings()
    client = LocalLLMClient()
    proc = subprocess.Popen(
        [shutil.which("gpu-rm") or "gpu-rm", "run", "--job", "gpu-compute",
         "--gpu-count", "2", "--vram", "12000,15600", "--", "sleep", "8"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 15
    busy = False
    while time.time() < deadline:
        try:
            client.ask("Say OK.", effort="off", max_tokens=4, timeout=2)
        except ResourceBusy:
            busy = True
            break
        time.sleep(1)
    if not busy:
        raise RuntimeError("request was not blocked during GPU compute")
    ps = subprocess.run([LMS, "ps"], check=True, capture_output=True, text=True, timeout=60).stdout
    if "qwen4-35b-a3b" in ps:
        raise RuntimeError("model reloaded during GPU compute")
    time.sleep(10)
    try:
        result = client.ask("Say OK.", effort="off", max_tokens=8, timeout=60)
        return f"blocked then recovered ({result.text.strip()[:12]})"
    finally:
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    check("autostart entry", autostart)
    check("LM Studio API", api)
    check("GPU resource manager", gpu_manager)
    check("JIT load", jit_load)
    check("idle TTL", ttl)
    check("GPU compute eviction", eviction)
    failed = sum(1 for _, ok, _ in results if not ok)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
