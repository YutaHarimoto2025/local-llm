#!/usr/bin/env python3
"""Measure feat.hari VRAM and speed for one tensor split."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_original_spec as base  # noqa: E402

from local_llm.config import load_settings  # noqa: E402
from local_llm.gpu import GpuManagerClient  # noqa: E402


def run(split: str, context: int, parallel: int, out: Path) -> dict:
    base._kill_servers()
    base.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = base.LOG_DIR / f"split-{split.replace(',', '-')}-{context}-{parallel}.log"
    command = [
        str(base.SERVER), "-m", str(base.MODEL), "-mm", str(base.MMPROJ),
        "-c", str(context), "-np", str(parallel), "-fa", "on", "-kvu",
        "-ctk", "q4_0", "-ctv", "q4_0", "-sm", "layer", "-ts", split,
        "-ngl", "all", "-b", "1024", "-ub", "256", "-a", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", "8791", "--jinja",
        "--reasoning-format", "deepseek", "--no-webui", "--no-mmproj-offload",
        "--log-file", str(log_path),
    ]
    settings = load_settings()
    started = time.monotonic()
    with GpuManagerClient(settings.rm_socket).lease(job="qwen4-original", timeout=600, load=False):
        log = log_path.open("ab")
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("llama-server exited")
                try:
                    if base._post("Reply with exactly: OK", 4):
                        break
                except Exception:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("not ready")
            vram = base._vram()
            filler = "The inspection log records routine results for the assembly line. " * 220
            response = base._post(
                filler + "\nSummarize the log in about 250 words, focusing on routine results.",
                256,
            )
            timings = response.get("timings") or {}
            payload = {
                "split": split, "context": context, "parallel": parallel, "ok": True,
                "load_plus_warmup_s": round(time.monotonic() - started, 2),
                "vram": vram,
                "prompt_tokens": response.get("usage", {}).get("prompt_tokens"),
                "decode_tps": round(timings.get("predicted_per_second", 0), 1),
                "prefill_tps": round(timings.get("prompt_per_second", 0), 1),
            }
        except Exception as exc:  # noqa: BLE001
            detail = ""
            try:
                detail = log_path.read_text(errors="replace").strip().splitlines()[-1]
            except (OSError, IndexError):
                pass
            payload = {"split": split, "context": context, "parallel": parallel,
                       "ok": False, "error": str(exc), "detail": detail, "vram": base._vram()}
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
            base._kill_servers()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(payload, ensure_ascii=False))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--context", type=int, default=393216)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.split, args.context, args.parallel, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
