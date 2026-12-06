#!/usr/bin/env python3
"""Analyze one saved reasoning trace (JSON) and print the loop report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from local_llm.reasoning import analyze_trace  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="JSON trace file or directory of JSON traces")
    parser.add_argument("--json", action="store_true", help="print the full report")
    args = parser.parse_args()
    path = Path(args.trace)
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    for file in files:
        report = analyze_trace(json.loads(file.read_text()))
        if args.json:
            print(json.dumps({"trace": str(file), "report": report.to_dict()}, ensure_ascii=False, indent=1))
            continue
        print(f"{file}: loop={report.loop_detected} score={report.loop_score} "
              f"types={','.join(report.loop_types) or '-'} redundant={report.estimated_redundant_token_ratio}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
