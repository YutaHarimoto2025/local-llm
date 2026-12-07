#!/usr/bin/env python3
"""Check whether feat.hari can load a given context/parallel configuration."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_original_spec as base  # noqa: E402

from local_llm.config import load_settings  # noqa: E402
from local_llm.gpu import GpuManagerClient  # noqa: E402

URL = base.URL


def run(context: int, parallel: int, out: Path) -> dict:
    base._kill_servers()
    base.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = base.LOG_DIR / f"context-{context}-{parallel}.log"
    command = [
        str(base.SERVER), "-m", str(base.MODEL), "-mm", str(base.MMPROJ),
        "-c", str(context), "-np", str(parallel), "-fa", "on", "-kvu",
        "-ctk", "q4_0", "-ctv", "q4_0", "-sm", "layer", "-ts", "0.38,0.62",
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
                    raise RuntimeError("llama-server exited during load")
                try:
                    with urllib.request.urlopen(URL + "/health", timeout=2) as response:
                        if json.loads(response.read() or b"{}").get("status") == "ok":
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("llama-server did not become ready")
            payload = {
                "context": context, "parallel": parallel, "ok": True,
                "load_s": round(time.monotonic() - started, 2),
                "vram": base._vram(),
            }
        except Exception as exc:  # noqa: BLE001
            detail = ""
            try:
                detail = log_path.read_text(errors="replace").strip().splitlines()[-1]
            except (OSError, IndexError):
                pass
            payload = {"context": context, "parallel": parallel, "ok": False,
                       "error": str(exc), "detail": detail, "vram": base._vram()}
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
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.context, args.parallel, Path(args.out)), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
