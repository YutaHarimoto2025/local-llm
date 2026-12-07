#!/usr/bin/env python3
"""Measure feat.hari decode/prefill with optional speculative decoding.

The GPU Resource Manager lease is held for the whole run; the adapter is not
used because this script starts llama-server itself with experimental flags.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from local_llm.config import load_settings
from local_llm.gpu import GpuManagerClient

HOME = Path.home()
SERVER = HOME / "opt/llama.cpp-feat-hari/build-feat-hari/bin/llama-server"
MODEL = HOME / ".lmstudio/models/lmstudio-community/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf"
MMPROJ = HOME / ".lmstudio/models/lmstudio-community/Qwen4-35B-A3B-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf"
URL = "http://127.0.0.1:8791"
LOG_DIR = HOME / ".cache/feat-hari/spec-bench"

WORKLOADS = (
    ("counting", "Write the integers from 1 to 300 separated by commas. Output only the numbers.", 512),
    ("prose", "Explain in about 250 words why prefix caching reduces time to first token.", 512),
    ("code", "Write a Python function fib_mod(n, mod) using fast doubling. Output only code.", 512),
    ("repeat", "Repeat the sentence 'The quick brown fox jumps over the lazy dog.' 100 times. Output only the sentences.", 512),
)


def _kill_servers() -> None:
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        text = b" ".join(cmdline).decode(errors="replace")
        if "llama.cpp-feat-hari" in text and "llama-server" in text:
            found.append(int(entry.name))
    for pid in found:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if not any(Path(f"/proc/{pid}").exists() for pid in found):
            return
        time.sleep(0.5)
    for pid in found:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _metrics() -> dict[str, float]:
    try:
        with urllib.request.urlopen(URL + "/metrics", timeout=3) as response:
            text = response.read().decode()
    except OSError:
        return {}
    values = {}
    for line in text.splitlines():
        if line.startswith("llamacpp:spec_decode_"):
            name, _, value = line.partition(" ")
            values[name.split(":", 1)[1]] = float(value)
    return values


def _wait_ready(timeout: float = 300) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(URL + "/health", timeout=2) as response:
                if json.loads(response.read() or b"{}").get("status") == "ok":
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("llama-server did not become ready")


def _post(prompt: str, max_tokens: int) -> dict:
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "reasoning_effort": "none",
    }).encode()
    request = urllib.request.Request(
        URL + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = json.loads(response.read())
    return {"wall_s": round(time.monotonic() - started, 3), **payload}


def _vram() -> list[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader"],
            text=True, timeout=5,
        )
    except Exception:
        return []
    return [line.strip() for line in out.strip().splitlines()]


def run(spec: str, extra: list[str], out: Path) -> dict:
    _kill_servers()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{spec.replace(':', '-')}.log"
    command = [
        str(SERVER), "-m", str(MODEL), "-mm", str(MMPROJ),
        "-c", "393216", "-np", "4", "-fa", "on", "-kvu",
        "-ctk", "q4_0", "-ctv", "q4_0", "-sm", "layer", "-ts", "0.38,0.62",
        "-ngl", "all", "-b", "1024", "-ub", "256", "-a", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", "8791", "--jinja",
        "--reasoning-format", "deepseek", "--no-webui", "--no-mmproj-offload",
        "--metrics", "--log-file", str(log_path),
    ]
    if spec != "none":
        command += ["--spec-type", spec]
    command += extra
    settings = load_settings()
    gpu = GpuManagerClient(settings.rm_socket)
    with gpu.lease(job="qwen4-original", timeout=300, load=False):
        log = log_path.open("ab")
        env = dict(os.environ)
        if os.environ.get("FEAT_HARI_TRACE"):
            env["LLAMA_TRACE"] = "1"
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        try:
            _wait_ready()
            _post("Reply with exactly: warmup", 8)
            try:
                with urllib.request.urlopen(URL + "/props", timeout=3) as response:
                    props = json.loads(response.read() or b"{}")
            except OSError:
                props = {}
            results = []
            for name, prompt, limit in WORKLOADS:
                before = _metrics()
                response = _post(prompt, limit)
                after = _metrics()
                timings = response.get("timings") or {}
                usage = response.get("usage") or {}
                spec_stats = {
                    "draft": after.get("spec_decode_num_draft_tokens_total", 0) - before.get("spec_decode_num_draft_tokens_total", 0),
                    "accepted": after.get("spec_decode_num_accepted_tokens_total", 0) - before.get("spec_decode_num_accepted_tokens_total", 0),
                    "steps": after.get("spec_decode_num_drafts_total", 0) - before.get("spec_decode_num_drafts_total", 0),
                }
                spec_stats["acceptance"] = round(
                    spec_stats["accepted"] / spec_stats["draft"], 4) if spec_stats["draft"] else None
                spec_stats["mean_accepted"] = round(
                    1 + spec_stats["accepted"] / spec_stats["steps"], 3) if spec_stats["steps"] else None
                results.append({
                    "name": name,
                    "wall_s": response["wall_s"],
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "prefill_tps": round(timings.get("prompt_per_second", 0), 1),
                    "decode_tps": round(timings.get("predicted_per_second", 0), 1),
                    "spec": spec_stats,
                    "text_head": (response.get("choices", [{}])[0].get("message", {}).get("content") or "")[:60],
                })
            payload = {
                "spec": spec,
                "spec_args": extra,
                "command": command,
                "vram_after_load": _vram(),
                "speculative_props": props.get("default_generation_settings", {}).get("speculative"),
                "workloads": results,
            }
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
            return payload
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
            _kill_servers()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", default="none")
    parser.add_argument("--out", required=True)
    parser.add_argument("--extra", default="")
    args = parser.parse_args()
    payload = run(args.spec, shlex.split(args.extra), Path(args.out))
    for row in payload["workloads"]:
        print(f'{args.spec:14} {row["name"]:9} decode={row["decode_tps"]:7.1f} '
              f'prefill={row["prefill_tps"]:7.1f} wall={row["wall_s"]:6.2f} '
              f'accept={row["spec"]["acceptance"]} mean={row["spec"]["mean_accepted"]}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
