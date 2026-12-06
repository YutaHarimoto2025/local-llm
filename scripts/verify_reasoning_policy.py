#!/usr/bin/env python3
"""Inspect the latest OpenCode reasoning-policy decisions.

The plugin writes one JSON line per model request when debug is enabled:
  LOCAL_LLM_POLICY_DEBUG=1 opencode run "..."
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", default="~/.local/share/opencode/reasoning-policy.jsonl")
    parser.add_argument("--lines", type=int, default=10)
    parser.add_argument("--expect", choices=["applied", "skipped", "any"], default="any")
    args = parser.parse_args()
    path = Path(args.log).expanduser()
    if not path.exists():
        print(f"no policy log at {path}; set LOCAL_LLM_POLICY_DEBUG=1 and run a request")
        return 2
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if args.expect == "applied":
        rows = [row for row in rows if row.get("applied")]
    elif args.expect == "skipped":
        rows = [row for row in rows if not row.get("applied")]
    if not rows:
        print(f"no matching entries in {path}")
        return 1
    for row in rows[-args.lines:]:
        print(json.dumps(row, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
