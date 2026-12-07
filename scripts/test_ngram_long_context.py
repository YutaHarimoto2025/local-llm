#!/usr/bin/env python3
"""Long-context needle test for none vs ngram-mod."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_original_spec as base  # noqa: E402

from local_llm.config import load_settings  # noqa: E402
from local_llm.gpu import GpuManagerClient  # noqa: E402

SPEC = ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-min", "48",
        "--spec-ngram-mod-n-max", "64", "--spec-ngram-mod-n-match", "24"]


def make_prompt(target_tokens: int) -> str:
    filler = "The inspection log records routine results for the assembly line. "
    reps = max(1, int(target_tokens * 3.2) // len(filler))
    text = filler * reps
    needle = "The secret maintenance code is 7391. "
    middle = len(text) // 2
    text = text[:middle] + needle + text[middle:]
    return text + "\nQuestion: What is the secret maintenance code? Answer with only the four digits."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", default="none", choices=["none", "ngram-mod"])
    parser.add_argument("--tokens", type=int, default=65536)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base._kill_servers()
    base.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = base.LOG_DIR / f"long-{args.spec}-{args.tokens}.log"
    command = [
        str(base.SERVER), "-m", str(base.MODEL), "-mm", str(base.MMPROJ),
        "-c", "393216", "-np", "4", "-fa", "on", "-kvu",
        "-ctk", "q4_0", "-ctv", "q4_0", "-sm", "layer", "-ts", "0.38,0.62",
        "-ngl", "all", "-b", "1024", "-ub", "256", "-a", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", "8791", "--jinja",
        "--reasoning-format", "deepseek", "--no-webui", "--no-mmproj-offload",
        "--metrics", "--log-file", str(log_path),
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
            prompt = make_prompt(args.tokens)
            response = base._post(prompt, 16)
            text = response["choices"][0]["message"].get("content") or ""
            payload = {
                "spec": args.spec, "target_tokens": args.tokens,
                "prompt_tokens": response["usage"].get("prompt_tokens"),
                "answer": text.strip(), "ok": "7391" in text,
                "timings": response.get("timings"),
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
            base._kill_servers()
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
