#!/usr/bin/env python3
"""Measure prefix-cache reuse: same long prompt twice, then a changed prompt."""
from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import replace
from pathlib import Path

from local_llm import LocalLLMClient
from local_llm.config import load_settings

ROOT = Path(__file__).resolve().parents[1]
FILLER = "The inspection log records a routine result for station seven. "


def run(client: LocalLLMClient, prompt: str) -> dict:
    result = None
    for event in client.stream(prompt, effort="off", max_tokens=32, temperature=0.0):
        if event.kind == "done":
            result = event.result
    return {
        "prompt_tokens": result.usage.prompt_tokens,
        "ttft_s": round(result.ttft_s, 3) if result.ttft_s is not None else None,
        "total_s": None,
        "finish_reason": result.finish_reason,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backends", default="lmstudio,yasakani")
    parser.add_argument("--tokens", type=int, default=16000)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "benchmarks" / "results" / "20261206_prefix_cache.json")
    args = parser.parse_args()
    settings = replace(load_settings(), default_effort="off")
    payload = {"meta": {"date": "2026-12-06", "target_tokens": args.tokens,
                        "note": "same prompt twice; the third prompt changes the last block"}, "rows": []}
    for backend in args.backends.split(","):
        client = LocalLLMClient(settings=settings, backend=backend)
        nonce = uuid.uuid4().hex
        body = (FILLER * (args.tokens * 3 // len(FILLER))) + f"\nRecord {nonce}."
        cold = run(client, body + "\nReply OK.")
        warm = run(client, body + "\nReply OK.")
        changed = run(client, body + "\nReply YES.")
        payload["rows"].append({"backend": backend, "cold": cold, "warm": warm, "changed": changed})
        print(backend, "cold", cold["ttft_s"], "warm", warm["ttft_s"], "changed", changed["ttft_s"], flush=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
