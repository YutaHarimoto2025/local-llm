#!/usr/bin/env python3
"""Run the agent task suite across backends, efforts and task types."""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

from local_llm.config import load_settings
from local_llm.reasoning.agent import TASKS, run_agent_case


def _mean(values: list[int | float | None], digits: int) -> float | None:
    observed = [value for value in values if value is not None]
    return round(statistics.mean(observed), digits) if observed else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backends", default="lmstudio,original,yasakani")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--variants", default="")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    settings = load_settings()
    payload: dict = {"meta": {"timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                              "tasks": args.tasks.split(","),
                              "timeout_s": args.timeout, "runs_per_task": 1}, "results": []}
    with args.out.open("x") as output:
        json.dump(payload, output, ensure_ascii=False, indent=2)
    for backend in args.backends.split(","):
        spec = settings.backends[backend]
        variants = args.variants.split(",") if args.variants else spec.efforts
        for variant in variants:
            if variant not in spec.efforts:
                continue
            for task in args.tasks.split(","):
                try:
                    result = run_agent_case(
                        backend=backend, model=spec.model, variant=variant,
                        task=task, timeout=args.timeout,
                    )
                except Exception as exc:  # keep the matrix going
                    result = {"backend": backend, "variant": variant, "task": task,
                              "ok": False, "error": repr(exc), "seconds": None,
                              "tokens": {}, "checks": {}, "report": {}}
                payload["results"].append(result)
                args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
                print(f"{backend}/{variant} {task}: ok={result['ok']} "
                      f"s={result.get('seconds')} tokens={result.get('tokens')} "
                      f"loops={result.get('report', {}).get('loop_types')}", flush=True)

    groups: dict[str, list[dict]] = {}
    for result in payload["results"]:
        groups.setdefault(f"{result['backend']}/{result['variant']}", []).append(result)
    payload["summary"] = {
        key: {
            "success_rate": round(sum(bool(r["ok"]) for r in rows) / len(rows), 3),
            "mean_seconds": _mean([row.get("seconds") for row in rows], 1),
            "mean_output_tokens": _mean([row["tokens"].get("output") for row in rows], 0),
            "mean_reasoning_tokens": _mean([row["tokens"].get("reasoning") for row in rows], 0),
            "loop_tasks": sum(bool(r.get("report", {}).get("loop_types")) for r in rows),
        }
        for key, rows in groups.items()
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
