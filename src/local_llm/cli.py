"""Command line interface for direct local-LLM delegation."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

from .client import LocalLLMClient
from .config import EFFORTS, load_settings
from .errors import LocalLLMError


def _read_prompt(args: argparse.Namespace) -> str:
    if args.prompt:
        return " ".join(args.prompt)
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("prompt is required (argument or stdin)")


def _with_instructions(system: str | None, name: str) -> str | None:
    if name == "none":
        return system
    from .instructions import InstructionSet, append_once

    return append_once(system, InstructionSet.parse(name).suffix())


def _result_payload(result: Any) -> dict[str, Any]:
    return {
        "text": result.text,
        "reasoning": result.reasoning,
        "model": result.model,
        "effort": result.effort,
        "usage": {
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
            "reasoning_tokens": result.usage.reasoning_tokens,
        },
        "ttft_s": result.ttft_s,
        "total_s": round(result.total_s, 3),
        "tokens_per_second": round(result.tokens_per_second, 1) if result.tokens_per_second else None,
        "finish_reason": result.finish_reason,
    }


def cmd_ask(args: argparse.Namespace) -> int:
    client = LocalLLMClient(backend=args.backend)
    prompt = _read_prompt(args)
    attached = [Path(path).read_text() for path in args.file or []]
    if attached:
        prompt = "\n\n".join([*attached, prompt])
    images = [Path(path) for path in args.image or []]
    system = _with_instructions(args.system, args.instructions)
    try:
        if args.stream:
            for event in client.stream(
                prompt,
                effort=args.effort,
                system=system,
                images=images,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
            ):
                if event.kind == "done":
                    if args.json and event.result:
                        print(json.dumps(_result_payload(event.result), ensure_ascii=False))
                    continue
                if not args.json:
                    print(event.text, end="", flush=True)
            if not args.json:
                print()
            return 0
        result = client.ask(
            prompt,
            effort=args.effort,
            system=system,
            images=images,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
        )
    except LocalLLMError as exc:
        if args.json:
            print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, ensure_ascii=False))
        else:
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(_result_payload(result), ensure_ascii=False))
    else:
        print(result.text)
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    tasks = json.loads(Path(args.tasks).read_text())
    if not isinstance(tasks, list):
        raise SystemExit("tasks file must contain a JSON array")
    client = LocalLLMClient(backend=args.backend)
    prompts = [task if isinstance(task, str) else task["prompt"] for task in tasks]
    effort = args.effort or client.effort
    system = _with_instructions(None, args.instructions)
    results = client.ask_many(
        prompts, effort=effort, max_parallel=args.parallel, system=system,
    )
    payload: list[dict[str, Any]] = []
    failures = 0
    for task, result in zip(tasks, results):
        if isinstance(result, Exception):
            failures += 1
            payload.append({"task": task, "error": type(result).__name__, "message": str(result)})
        else:
            payload.append({"task": task, "result": _result_payload(result)})
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
    else:
        for item in payload:
            if "error" in item:
                print(f"[error] {item['error']}: {item['message']}")
            else:
                text = item["result"]["text"].strip().replace("\n", " ")[:120]
                print(f"[ok] {text}")
    return 1 if failures == len(payload) else 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .benchmark import run_benchmark, run_reasoning_benchmark

    out_dir = Path(args.out) if args.out else None
    if args.suite and args.suite.startswith("reasoning"):
        try:
            summary = run_reasoning_benchmark(
                suite=args.suite,
                trace_path=args.trace,
                backend=args.backend,
                effort=args.effort or "high",
                runs=args.runs,
                quick=args.quick,
                sweep=args.sweep,
                out_dir=out_dir,
                limit=args.limit,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                instructions=args.instructions,
                sampling_configs=args.sampling_configs.split(",") if args.sampling_configs else None,
            )
        except LocalLLMError as exc:
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        return 0 if summary.get("ok") else 2
    names = (
        sorted(load_settings().backends) if args.backend == "all" else [args.backend]
    )
    summaries = [
        run_benchmark(
            LocalLLMClient(backend=name),
            quick=args.quick,
            suite=args.suite,
            runs=args.runs,
            detailed=args.detailed,
            out_dir=out_dir,
            effort=args.effort,
        )
        for name in names
    ]
    return 0 if all(summary.get("ok") for summary in summaries) else 2


def cmd_status(args: argparse.Namespace) -> int:
    settings = load_settings()
    from .gpu import GpuManagerClient

    payload: dict[str, Any] = {
        "settings": {
            "base_url": settings.base_url,
            "model": settings.model,
            "effort": settings.default_effort,
            "max_parallel": settings.max_parallel,
        }
    }
    try:
        payload["gpu"] = GpuManagerClient(settings.rm_socket).status()
    except LocalLLMError as exc:
        payload["gpu"] = {"error": str(exc)}
    try:
        with urllib.request.urlopen(settings.base_url.rstrip("/") + "/models", timeout=5) as response:
            payload["lmstudio"] = [item["id"] for item in json.loads(response.read()).get("data", [])]
    except Exception as exc:  # noqa: BLE001 - status must not fail
        payload["lmstudio"] = {"error": str(exc)}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
        return 0
    gpu_data = payload["gpu"]
    if "error" in gpu_data:
        print(f"GPU manager: {gpu_data['error']}")
    elif gpu_data.get("gpu_error"):
        print(f"GPU manager: GPU inventory unavailable: {gpu_data['gpu_error']}")
    else:
        for info in gpu_data.get("gpus", []):
            print(f"GPU{info['index']} used={info['used_mb']} free={info['free_mb']} pending={info['pending_mb']}")
        for lease in gpu_data.get("leases", []):
            profile = f" profile={lease['profile']}" if lease.get("profile") else ""
            print(f"lease {lease['job']} prio={lease['priority']} state={lease['state']}{profile}")
    print(f"LM Studio models: {payload['lmstudio']}")
    for name, backend in settings.backends.items():
        print(f"backend {name}: {backend.base_url} model={backend.model} job={backend.job}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .proxy import serve

    client = LocalLLMClient(backend=args.backend)
    default_port = {"yasakani": 8766, "original": 8767}.get(client.backend.name, 1240)
    port = args.port or default_port
    serve(client, args.host, port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="local-llm", description="Direct Qwen4 client")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="send one prompt")
    ask.add_argument("prompt", nargs="*")
    ask.add_argument("--effort", choices=EFFORTS)
    ask.add_argument("--backend")
    ask.add_argument("--system")
    ask.add_argument("--file", action="append")
    ask.add_argument("--image", action="append")
    ask.add_argument("--max-tokens", type=int)
    ask.add_argument("--temperature", type=float)
    ask.add_argument("--timeout", type=float)
    ask.add_argument("--stream", action="store_true")
    ask.add_argument("--json", action="store_true")
    ask.add_argument("--instructions", choices=["none", "anti-loop", "japanese", "both"], default="none")
    ask.set_defaults(func=cmd_ask)

    batch = sub.add_parser("batch", help="run a JSON list of tasks in parallel")
    batch.add_argument("tasks")
    batch.add_argument("--parallel", type=int, default=4)
    batch.add_argument("--effort", choices=EFFORTS)
    batch.add_argument("--backend")
    batch.add_argument("--json", action="store_true")
    batch.add_argument("--instructions", choices=["none", "anti-loop", "japanese", "both"], default="none")
    batch.set_defaults(func=cmd_batch)

    bench = sub.add_parser("benchmark", help="run quality/performance benchmarks")
    bench.add_argument("--quick", action="store_true")
    bench.add_argument("--suite", choices=[
        "coding", "vision", "math", "effort", "parallel", "performance",
        "quality", "quality-dev",
        "reasoning-detector", "reasoning-efficiency", "reasoning-agent",
    ])
    bench.add_argument("--trace", help="saved reasoning trace JSON (reasoning-detector)")
    bench.add_argument("--backend", default="lmstudio")
    bench.add_argument("--effort", choices=EFFORTS)
    bench.add_argument("--sweep", choices=["sampling", "instructions"])
    bench.add_argument("--sampling-configs", help="comma-separated subset of B0,P2,R2,T1,...")
    bench.add_argument("--instructions", choices=["none", "anti-loop", "japanese", "both"], default="none")
    bench.add_argument("--limit", type=int)
    bench.add_argument("--max-tokens", type=int, default=2400)
    bench.add_argument("--timeout", type=float)
    bench.add_argument("--detailed", action="store_true")
    bench.add_argument("--runs", type=int, default=2)
    bench.add_argument("--out")
    bench.set_defaults(func=cmd_benchmark)

    proxy = sub.add_parser("serve", help="admission proxy in front of a backend")
    proxy.add_argument("--backend")
    proxy.add_argument("--host", default="127.0.0.1")
    proxy.add_argument("--port", type=int)
    proxy.set_defaults(func=cmd_serve)

    status = sub.add_parser("status", help="show GPU manager and LM Studio state")
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
