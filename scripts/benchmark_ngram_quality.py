#!/usr/bin/env python3
"""Run the fixed 50-question set against an ngram-mod llama-server.

The server is started manually under a GPU RM lease, then the normal client is
used so the result format and grading stay identical to the standard suite.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_original_spec as base  # noqa: E402

from local_llm.benchmark import BENCH, run_benchmark  # noqa: E402
from local_llm.client import LocalLLMClient  # noqa: E402
from local_llm.config import load_settings  # noqa: E402
from local_llm.gpu import GpuManagerClient  # noqa: E402

SPEC = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "48",
        "--spec-ngram-mod-n-max", "64", "--spec-ngram-mod-n-match", "24"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effort", default="high")
    parser.add_argument("--spec", default="ngram-mod", choices=["none", "ngram-mod"])
    parser.add_argument("--server", default="")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=393216)
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args()
    if args.server:
        base.SERVER = Path(args.server).expanduser()

    base._kill_servers()
    base.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = base.LOG_DIR / "quality-ngram-mod.log"
    command = [
        str(base.SERVER), "-m", str(base.MODEL), "-mm", str(base.MMPROJ),
        "-c", str(args.context), "-np", str(args.parallel), "-fa", "on", "-kvu",
        "-ctk", "q4_0", "-ctv", "q4_0", "-sm", "layer", "-ts", "0.38,0.62",
        "-ngl", "all", "-b", "1024", "-ub", "256", "-a", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", "8791", "--jinja",
        "--reasoning-format", "deepseek", "--no-webui", "--no-mmproj-offload",
        "--log-file", str(log_path),
    ]
    if args.spec == "ngram-mod":
        command += SPEC
    settings = load_settings()
    with GpuManagerClient(settings.rm_socket).lease(job="qwen4-original", timeout=600, load=False):
        log = log_path.open("ab")
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            base._wait_ready(600)
            client = LocalLLMClient(backend="original")
            summary = run_benchmark(
                client, suite="quality", runs=1, effort=args.effort, out_dir=args.out,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=1))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
            base._kill_servers()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
