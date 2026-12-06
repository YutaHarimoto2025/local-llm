"""GPU Resource Manager client. Every inference request holds a shared lease."""
from __future__ import annotations

import json
import socket
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .errors import ResourceBusy, ResourceUnavailable


class GpuManagerClient:
    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path

    def _connect(self) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        try:
            sock.connect(str(self.socket_path))
        except OSError as exc:
            sock.close()
            raise ResourceUnavailable(f"gpu resource manager unavailable: {exc}") from exc
        return sock

    def status(self) -> dict[str, Any]:
        sock = self._connect()
        try:
            sock.sendall(b'{"op": "status"}\n')
            data = b""
            while not data.endswith(b"\n"):
                chunk = sock.recv(65536)
                if not chunk:
                    break
                data += chunk
            return json.loads(data or b"{}")
        except OSError as exc:
            raise ResourceUnavailable(f"gpu resource manager error: {exc}") from exc
        finally:
            sock.close()

    @contextmanager
    def lease(
        self,
        job: str = "qwen4",
        timeout: float | None = None,
        load: bool = False,
        min_context: int | None = None,
    ) -> Iterator[None]:
        sock = self._connect()
        request: dict[str, Any] = {"op": "acquire", "job": job, "timeout": timeout}
        if load:
            request["load"] = True
        if min_context is not None:
            request["min_context"] = min_context
        try:
            sock.sendall((json.dumps(request) + "\n").encode())
            # Admission may wait for the requested timeout, and starting a
            # backend (YASAKANI loads the model on demand) adds minutes.
            slack = 300.0 if load else 10.0
            sock.settimeout(None if timeout is None else timeout + slack)
            data = b""
            while not data.endswith(b"\n"):
                chunk = sock.recv(65536)
                if not chunk:
                    break
                data += chunk
            reply = json.loads(data or b"{}")
            if not reply.get("ok"):
                raise ResourceBusy(reply.get("error", "gpu capacity unavailable"))
            yield
        except OSError as exc:
            raise ResourceUnavailable(f"gpu resource manager connection lost: {exc}") from exc
        finally:
            sock.close()

    def compute_job_active(self) -> bool:
        try:
            status = self.status()
        except ResourceUnavailable:
            return False
        return any(
            lease.get("job") == "gpu-compute"
            and lease.get("state") in ("reserved", "active")
            for lease in status.get("leases", [])
        )
