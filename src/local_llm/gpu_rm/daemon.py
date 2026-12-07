"""Unix-socket daemon. One connection holds one lease."""
from __future__ import annotations

import json
import os
import select
import socket
import socketserver
import sys
import threading
import time
import traceback
from typing import Any

from .adapters import ExternalAdapter, LmStudioAdapter, OriginalAdapter, YasakaniAdapter
from .config import load_config
from .gpus import GpuUnavailable, NvidiaSmiProvider
from .manager import Manager


class Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        line = self.rfile.readline()
        if not line:
            return
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            self._send({"ok": False, "error": "invalid json"})
            return

        op = request.get("op")
        manager: Manager = self.server.manager  # type: ignore[attr-defined]

        if op == "status":
            self._send(manager.status())
            return

        if op == "acquire":
            waiter_box: dict[str, Any] = {}
            outcome: dict[str, Any] = {}
            finished = threading.Event()

            def run() -> None:
                try:
                    outcome["lease"] = manager.acquire(
                        job=request["job"],
                        gpus=tuple(request["gpus"]) if request.get("gpus") is not None else None,
                        count=request.get("gpu_count"),
                        vram=request.get("vram"),
                        timeout=request.get("timeout"),
                        min_context=request.get("min_context"),
                        register=lambda waiter: waiter_box.setdefault("waiter", waiter),
                    )
                except Exception as exc:  # noqa: BLE001 - reported to the caller
                    outcome["error"] = str(exc)
                finally:
                    finished.set()

            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            # A client that gives up closes its socket: drop the waiter instead
            # of leaving a ghost in the queue.
            while not finished.wait(0.25):
                if self._client_gone():
                    waiter = waiter_box.get("waiter")
                    if waiter is not None:
                        waiter.cancelled = True
                    finished.wait(5.0)
                    break

            lease = outcome.get("lease")
            if lease is None:
                self._send({"ok": False, "error": outcome.get("error", "no lease")})
                return
            if request.get("load"):
                try:
                    manager.load(lease)
                except Exception as exc:
                    manager.release(lease.id)
                    self._send({"ok": False, "error": f"load failed: {exc}"})
                    return
            try:
                self._send({"ok": True, "lease": lease.to_dict()})
                try:
                    while self.rfile.readline():
                        pass
                except OSError:
                    pass
            finally:
                manager.release(lease.id)
            return

        self._send({"ok": False, "error": f"unknown op: {op}"})

    def _client_gone(self) -> bool:
        try:
            ready, _, _ = select.select([self.connection], [], [], 0)
            if not ready:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _send(self, payload: dict[str, Any]) -> None:
        self.wfile.write((json.dumps(payload) + "\n").encode())
        self.wfile.flush()


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def _supervise(manager: Manager, interval: float) -> None:
    while True:
        try:
            manager.dispatch_once()
            manager.poll_external()
            manager.tick_idle()
        except GpuUnavailable:
            # The provider rate-limits and logs its own failures.
            pass
        except Exception:
            traceback.print_exc()
        time.sleep(interval)


def _socket_is_live(path: str) -> bool:
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.connect(path)
        return True
    except OSError:
        return False
    finally:
        probe.close()


def main() -> int:
    config = load_config()
    adapters = {
        "external": ExternalAdapter(),
        "lmstudio": LmStudioAdapter(),
        "original": OriginalAdapter(),
        "yasakani": YasakaniAdapter(),
    }
    manager = Manager(config, NvidiaSmiProvider(), adapters)
    socket_path = config.socket_path

    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists():
        if _socket_is_live(str(socket_path)):
            print(f"another daemon is already listening on {socket_path}", file=sys.stderr)
            return 1
        socket_path.unlink()

    server = Server(str(socket_path), Handler)
    server.manager = manager  # type: ignore[attr-defined]
    os.chmod(socket_path, 0o600)

    threading.Thread(
        target=_supervise,
        args=(manager, config.poll_interval),
        daemon=True,
    ).start()

    print(f"GPU resource manager listening on {socket_path}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        socket_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
