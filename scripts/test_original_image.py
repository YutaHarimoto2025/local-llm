#!/usr/bin/env python3
"""Smoke-test image input on a chosen feat.hari binary."""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_original_spec as base  # noqa: E402

from local_llm.config import load_settings  # noqa: E402
from local_llm.gpu import GpuManagerClient  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    server = Path(args.server).expanduser()
    base._kill_servers()
    base.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = base.LOG_DIR / "image-smoke.log"
    command = [
        str(server), "-m", str(base.MODEL), "-mm", str(base.MMPROJ),
        "-c", "393216", "-np", "4", "-fa", "on", "-kvu",
        "-ctk", "q4_0", "-ctv", "q4_0", "-sm", "layer", "-ts", "0.38,0.62",
        "-ngl", "all", "-b", "1024", "-ub", "256", "-a", "qwen4-35b-a3b",
        "--host", "127.0.0.1", "--port", "8791", "--jinja",
        "--reasoning-format", "deepseek", "--no-webui", "--no-mmproj-offload",
        "--log-file", str(log_path),
    ]
    settings = load_settings()
    with GpuManagerClient(settings.rm_socket).lease(job="qwen4-original", timeout=600, load=False):
        log = log_path.open("ab")
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            base._wait_ready(600)
            image = (base.HOME / ".lmstudio/models/lmstudio-community/Qwen4-35B-A3B-GGUF"
                     / "mmproj-Qwen4-35B-A3B-BF16.gguf")
            fixture = ROOT / "benchmarks/fixtures/shapes.png"
            data = base64.b64encode(fixture.read_bytes()).decode()
            body = json.dumps({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "What shapes and colors are in this image? One sentence."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
                ]}],
                "max_tokens": 80, "temperature": 0, "reasoning_effort": "none",
            }).encode()
            request = base.urllib.request.Request(
                base.URL + "/v1/chat/completions", data=body,
                headers={"Content-Type": "application/json"},
            )
            with base.urllib.request.urlopen(request, timeout=300) as response:
                payload = json.loads(response.read())
            text = payload["choices"][0]["message"].get("content") or ""
            result = {"server": str(server), "ok": "red" in text.lower() or "circle" in text.lower(),
                      "text": text, "usage": payload.get("usage")}
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
            base._kill_servers()
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
