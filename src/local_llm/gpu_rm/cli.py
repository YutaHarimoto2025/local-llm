"""Command line client."""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from typing import Any

from .config import load_config


def _call(request: dict[str, Any]) -> socket.socket:
    config = load_config()
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(str(config.socket_path))
    sock.sendall((json.dumps(request) + "\n").encode())
    return sock


def _recv_line(sock: socket.socket) -> dict[str, Any]:
    buffer = b""
    while not buffer.endswith(b"\n"):
        chunk = sock.recv(65536)
        if not chunk:
            break
        buffer += chunk
    return json.loads(buffer or b"{}")


def _request_from_args(args: argparse.Namespace) -> dict[str, Any]:
    request: dict[str, Any] = {"op": "acquire", "job": args.job, "timeout": args.timeout}
    if getattr(args, "gpus", None):
        request["gpus"] = [int(v) for v in args.gpus.split(",")]
    if getattr(args, "gpu_count", None):
        request["gpu_count"] = args.gpu_count
    if getattr(args, "vram", None):
        request["vram"] = [int(v) for v in args.vram.split(",")]
    return request


def cmd_status(args: argparse.Namespace) -> int:
    sock = _call({"op": "status"})
    with sock:
        data = _recv_line(sock)
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    if data.get("gpu_error"):
        print(f"GPU inventory unavailable: {data['gpu_error']}")
    for gpu in data.get("gpus", []):
        print(
            f"GPU{gpu['index']} total={gpu['total_mb']} used={gpu['used_mb']} "
            f"free={gpu['free_mb']} pending={gpu['pending_mb']}"
        )
    leases = data.get("leases", [])
    if leases:
        print("leases:")
        for lease in leases:
            flag = "adopted" if lease["adopted"] else "managed"
            profile = f" profile={lease['profile']}" if lease.get("profile") else ""
            print(
                f"  {lease['id']} job={lease['job']} prio={lease['priority']} "
                f"preemptible={lease['preemptible']} gpus={lease['gpus']} "
                f"state={lease['state']} ({flag}){profile}"
            )
    else:
        print("leases: none")
    waiters = data.get("waiters", [])
    if waiters:
        print("queue:")
        for waiter in waiters:
            print(f"  job={waiter['job']} prio={waiter['priority']}")
    return 0


def cmd_acquire(args: argparse.Namespace) -> int:
    sock = _call(_request_from_args(args))
    reply = _recv_line(sock)
    if not reply.get("ok"):
        print(reply.get("error", "acquire failed"), file=sys.stderr)
        sock.close()
        return 1
    lease = reply["lease"]
    print(f"granted lease {lease['id']} job={lease['job']} gpus={lease['gpus']}", flush=True)
    if args.once:
        sock.close()
        return 0
    print("holding lease; Ctrl-C to release", file=sys.stderr, flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if not args.command:
        print("missing command after --", file=sys.stderr)
        return 2
    sock = _call(_request_from_args(args))
    reply = _recv_line(sock)
    if not reply.get("ok"):
        print(reply.get("error", "acquire failed"), file=sys.stderr)
        sock.close()
        return 1
    try:
        return subprocess.run(args.command).returncode
    finally:
        sock.close()


def cmd_config(args: argparse.Namespace) -> int:
    config = load_config()
    print(f"config: {config.path}")
    print(f"socket: {config.socket_path}")
    for spec in config.jobs.values():
        print(
            f"job {spec.name}: priority={spec.priority} preemptible={spec.preemptible} "
            f"adapter={spec.adapter} gpus={spec.gpus} count={spec.gpu_count} "
            f"vram={spec.vram_mb}"
        )
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    config = load_config()
    ok = True
    try:
        sock = _call({"op": "status"})
        with sock:
            data = _recv_line(sock)
        print(f"daemon: ok ({config.socket_path})")
        print(f"gpus: {len(data.get('gpus', []))}")
    except OSError as exc:
        print(f"daemon: unavailable ({exc})")
        ok = False
    print(f"config: {config.path}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpu-rm", description="GPU Resource Manager")
    sub = parser.add_subparsers(dest="cmd", required=True)

    status = sub.add_parser("status", help="show GPUs, leases and the queue")
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=cmd_status)

    acquire = sub.add_parser("acquire", help="reserve resources and hold the lease")
    acquire.add_argument("--job", required=True)
    acquire.add_argument("--gpus", help="comma separated GPU indexes")
    acquire.add_argument("--gpu-count", type=int)
    acquire.add_argument("--vram", help="comma separated MiB per GPU")
    acquire.add_argument("--timeout", type=float)
    acquire.add_argument("--once", action="store_true", help="return immediately after granting")
    acquire.set_defaults(func=cmd_acquire)

    run = sub.add_parser("run", help="reserve, run a command, then release")
    run.add_argument("--job", required=True)
    run.add_argument("--gpus")
    run.add_argument("--gpu-count", type=int)
    run.add_argument("--vram")
    run.add_argument("--timeout", type=float)
    run.add_argument("command", nargs=argparse.REMAINDER)
    run.set_defaults(func=cmd_run)

    config = sub.add_parser("config", help="print the effective configuration")
    config.set_defaults(func=cmd_config)

    doctor = sub.add_parser("doctor", help="check daemon and configuration")
    doctor.set_defaults(func=cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "run" and args.command and args.command[0] == "--":
        args.command = args.command[1:]
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
