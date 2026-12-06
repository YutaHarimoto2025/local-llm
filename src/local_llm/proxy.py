"""Admission proxy in front of a backend's OpenAI-compatible API.

External agents (OpenCode, Cline, ...) point at this port instead of the
backend's own port, so every request takes a GPU resource-manager lease.  The
lease is what unloads the other backend's model, starts this one on demand and
keeps GPU compute ahead of both.  Without the proxy, a JIT load would race the
resident model for VRAM.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .client import LocalLLMClient

_HOP_HEADERS = {"host", "content-length", "connection", "transfer-encoding", "accept-encoding"}


def upstream_url(base: str, path: str) -> str:
    """Map a client path to the backend without doubling the /v1 prefix."""
    if path == "/v1" or path.startswith("/v1/"):
        return base + path[3:]
    root = base[:-3] if base.endswith("/v1") else base
    return root + path


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def _client(self) -> LocalLLMClient:
        return self.server.client  # type: ignore[attr-defined]

    @property
    def _upstream(self) -> str:
        return self._client.backend.base_url.rstrip("/")

    def log_message(self, fmt: str, *args: object) -> None:  # keep the journal quiet
        return

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        self._forward("GET", lease=False)

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        self._forward("POST", lease=True)

    def _forward(self, method: str, *, lease: bool) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_HEADERS}
        request = urllib.request.Request(
            upstream_url(self._upstream, self.path), data=body, headers=headers, method=method
        )
        manager = self._client.gpu
        backend = self._client.backend
        try:
            if lease:
                with manager.lease(
                    backend.job,
                    timeout=self._client.settings.request_timeout,
                    load=backend.needs_load,
                ):
                    self._relay(request)
            else:
                self._relay(request)
        except urllib.error.HTTPError as exc:
            self._error(exc.code, exc.read())
        except Exception as exc:  # noqa: BLE001 - the client must still get an answer
            self._error(502, json.dumps({"error": {"message": str(exc)}}).encode())

    def _relay(self, request: urllib.request.Request) -> None:
        try:
            with urllib.request.urlopen(request, timeout=None) as upstream:
                self.send_response(upstream.status)
                for key, value in upstream.headers.items():
                    if key.lower() not in _HOP_HEADERS:
                        self.send_header(key, value)
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    chunk = upstream.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except urllib.error.HTTPError as exc:
            self._error(exc.code, exc.read())

    def _error(self, code: int, payload: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)


def serve(client: LocalLLMClient, host: str, port: int) -> None:
    server = ThreadingHTTPServer((host, port), _Handler)
    server.client = client  # type: ignore[attr-defined]
    print(
        f"admission proxy for {client.backend.name}: http://{host}:{port}/v1"
        f" -> {client.backend.base_url}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
