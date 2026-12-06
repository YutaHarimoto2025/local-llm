"""Job-type adapters. The manager core stays application agnostic."""
from __future__ import annotations

import json
import os
import signal
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .manager import Lease


class AdapterError(RuntimeError):
    pass


class Adapter(Protocol):
    name: str

    def suspend(self, lease: "Lease") -> None: ...
    def resume(self, lease: "Lease") -> None: ...
    def loaded(self) -> set[str]: ...


class ExternalAdapter:
    """For jobs that manage their own GPU memory (GA, cuRobo, training, ...)."""

    name = "external"

    def suspend(self, lease: "Lease") -> None:
        raise AdapterError("external jobs are not preemptible by the manager")

    def resume(self, lease: "Lease") -> None:
        pass


def _vram_free_mb() -> dict[int, int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    free: dict[int, int] = {}
    for line in out.strip().splitlines():
        index, value = (int(part.strip()) for part in line.split(","))
        free[index] = value
    return free


def _lmstudio_servers() -> list[tuple[int, str]]:
    """llama-server processes that belong to LM Studio (its own JIT backends)."""
    found: list[tuple[int, str]] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            cmdline = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if not cmdline or not cmdline[0]:
            continue
        exe = cmdline[0].decode(errors="replace")
        if "llama-server" not in exe or "/.lmstudio/" not in exe:
            continue
        found.append((pid, " ".join(part.decode(errors="replace") for part in cmdline if part)))
    return found


def _freed(lease: "Lease") -> bool:
    free = _vram_free_mb()
    return all(free.get(gpu, 0) >= lease.vram_mb[gpu] for gpu in lease.gpus)


def _wait_freed(lease: "Lease", timeout: float, before: dict[int, int] | None = None) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _freed(lease):
            return True
        if before is not None:
            free = _vram_free_mb()
            if all(
                free.get(gpu, 0) - before.get(gpu, 0) >= max(256, lease.vram_mb[gpu] // 2)
                for gpu in lease.gpus
            ):
                return True
        time.sleep(0.5)
    return _freed(lease)


def _terminate(pids: list[int], sig: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


class _HttpProbe:
    """Small helper for the local OpenAI-compatible servers on loopback."""

    def __init__(self, base_url: str, timeout: float = 1.5) -> None:
        url = base_url.rstrip("/")
        # /health lives at the server root, not under the OpenAI /v1 prefix.
        self.base_url = url[: -len("/v1")] if url.endswith("/v1") else url
        self.timeout = timeout

    def health(self) -> dict | None:
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=self.timeout) as resp:
                return json.loads(resp.read() or b"{}")
        except (urllib.error.URLError, OSError, ValueError):
            return None


class LmStudioAdapter:
    """Unloads LM Studio models. Reload is JIT, so resume is a no-op."""

    name = "lmstudio"

    def __init__(self, base_url: str | None = None) -> None:
        self._lms = shutil.which("lms")
        url = (base_url or os.environ.get("LMS_URL", "http://127.0.0.1:1234/v1")).rstrip("/")
        self._api = url[: -len("/v1")] if url.endswith("/v1") else url

    def _run(self, *args: str) -> None:
        if not self._lms:
            raise AdapterError("lms CLI not found")
        try:
            subprocess.run(
                [self._lms, *args], check=True, capture_output=True, text=True, timeout=30
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise AdapterError(f"lms {' '.join(args)} failed: {exc}") from exc

    def loaded(self) -> set[str]:
        return self.loaded_models()

    def orphaned(self, min_age: float = 30.0) -> list[dict[str, object]]:
        """LM Studio backends that hold VRAM while the API reports unloaded."""
        loaded = self._api_loaded()
        if loaded:
            return []
        found: list[dict[str, object]] = []
        for pid, cmdline in _lmstudio_servers():
            try:
                age = float(
                    subprocess.check_output(
                        ["ps", "-o", "etimes=", "-p", str(pid)], text=True, timeout=5
                    ).strip() or 0
                )
            except (OSError, subprocess.SubprocessError, ValueError):
                age = 0.0
            if age < min_age:
                continue
            try:
                stat = Path(f"/proc/{pid}/stat").read_text().split()
                ppid = int(stat[3])
                start_ticks = int(stat[21])
            except (OSError, ValueError, IndexError):
                ppid, start_ticks = -1, 0
            found.append({
                "pid": pid,
                "ppid": ppid,
                "start_ticks": start_ticks,
                "age_s": round(age, 1),
                "cmdline": cmdline[:500],
            })
        return found

    def _api_loaded(self) -> set[str] | None:
        try:
            with urllib.request.urlopen(self._api + "/api/v0/models", timeout=2.0) as resp:
                body = json.loads(resp.read() or b"{}")
        except (urllib.error.URLError, OSError, ValueError):
            return None
        return {
            str(item.get("id"))
            for item in body.get("data", [])
            if str(item.get("state")) == "loaded" and item.get("id")
        }

    def loaded_models(self) -> set[str]:
        """Models the REST API reports as loaded.

        The API is authoritative: `lms ps` can stay empty while a JIT backend
        still holds the VRAM.  `lms ps` itself can hang when LM Studio is
        unhealthy, so it is a bounded fallback only.
        """
        loaded = self._api_loaded()
        if loaded is not None:
            return loaded
        if not self._lms:
            return set()
        try:
            proc = subprocess.run(
                [self._lms, "ps"], capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return set()
        if proc.returncode != 0:
            return set()
        models: set[str] = set()
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[2].isupper() and parts[0] != "IDENTIFIER":
                models.add(parts[0])
        return models

    def suspend(self, lease: "Lease") -> None:
        before = _vram_free_mb()
        try:
            if lease.model:
                self._run("unload", lease.model)
        except AdapterError:
            # A JIT backend the CLI forgot about still holds the VRAM.
            try:
                self._run("unload", "--all")
            except AdapterError:
                pass
        if _wait_freed(lease, 20.0, before):
            return
        # The API says "not loaded" but the VRAM is still taken: an orphaned
        # JIT backend. Only processes that are provably LM Studio's are killed.
        servers = _lmstudio_servers()
        if not servers:
            raise AdapterError(
                "VRAM not released and no LM Studio backend process found"
            )
        _terminate([pid for pid, _ in servers], signal.SIGTERM)
        if _wait_freed(lease, 10.0, before):
            return
        _terminate([pid for pid, _ in servers], signal.SIGKILL)
        if _wait_freed(lease, 10.0, before):
            return
        raise AdapterError(f"could not free VRAM for {lease.job}")

    def resume(self, lease: "Lease") -> None:
        pass


class YasakaniAdapter:
    """Starts and stops the on-demand YASAKANI server (systemd user unit).

    The server loads its model at start, so resume waits for /health to answer;
    suspend stops the unit, which frees the VRAM.
    """

    name = "yasakani"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        unit: str | None = None,
        model: str | None = None,
        start_timeout: float = 240.0,
        stop_timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url or os.environ.get("YASAKANI_URL", "http://127.0.0.1:8790/v1")
        self.unit = unit or os.environ.get("YASAKANI_UNIT", "yasakani-serve")
        self.model = model or os.environ.get("YASAKANI_MODEL", "qwen4-yasakani")
        self.start_timeout = start_timeout
        self.stop_timeout = stop_timeout
        self._probe = _HttpProbe(self.base_url)
        self._systemctl = shutil.which("systemctl")
        parsed = urllib.parse.urlsplit(self.base_url)
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)

    def _health_model(self) -> str | None:
        body = self._probe.health()
        if not body or body.get("status") != "ok":
            return None
        return str(body.get("model") or self.model)

    def loaded(self) -> set[str]:
        model = self._health_model()
        return {model} if model else set()

    def _unit(self, *args: str) -> None:
        if not self._systemctl:
            raise AdapterError("systemctl not found")
        proc = subprocess.run(
            [self._systemctl, "--user", *args], capture_output=True, text=True, timeout=120
        )
        if proc.returncode != 0:
            raise AdapterError(
                f"systemctl --user {' '.join(args)} failed: {proc.stderr.strip()}"
            )

    def _wait(self, up: bool, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if (self._health_model() is not None) is up:
                return
            if up and self._active_state() in ("failed", "inactive"):
                raise AdapterError(f"{self.unit} entered {self._active_state()} before becoming ready")
            time.sleep(0.5)
        raise AdapterError(
            f"yasakani did not {'start' if up else 'stop'} within {timeout:.0f}s"
        )

    def _port_open(self) -> bool:
        try:
            with socket.create_connection((self._host, self._port), timeout=0.5):
                return True
        except OSError:
            return False

    def _port_bindable(self) -> bool:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.bind((self._host, self._port))
            return True
        except OSError:
            return False
        finally:
            probe.close()

    def _wait_port(self, should_open: bool, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            ready = self._port_open() if should_open else self._port_bindable()
            if ready:
                return
            time.sleep(0.5)
        state = "open" if should_open else "bindable"
        raise AdapterError(f"{self.unit}: port {self._port} did not become {state}")

    def _reset_failed(self) -> None:
        try:
            self._unit("reset-failed", self.unit)
        except AdapterError:
            pass

    def _active_state(self) -> str:
        if not self._systemctl:
            return "unknown"
        proc = subprocess.run(
            [self._systemctl, "--user", "show", "-p", "ActiveState", "--value", self.unit],
            capture_output=True, text=True, timeout=30,
        )
        return proc.stdout.strip() or "unknown"

    def resume(self, lease: "Lease") -> None:
        if self._health_model() is not None:
            return
        # A server that is already starting owns the port. Wait for it rather
        # than stopping it; concurrent requests reach this method.
        if self._port_open():
            try:
                self._wait(True, self.start_timeout)
                return
            except AdapterError:
                self._unit("stop", self.unit)
                self._wait_port(False, self.stop_timeout)
        self._reset_failed()
        for attempt in range(2):
            self._unit("start", self.unit)
            try:
                self._wait(True, self.start_timeout)
                self._wait_port(True, 5.0)
                return
            except AdapterError:
                if attempt:
                    raise
                # The old process can still hold the port for a moment after
                # systemctl reports it stopped. Clear it and retry once.
                self._unit("stop", self.unit)
                self._wait_port(False, self.stop_timeout)
                self._reset_failed()
                time.sleep(3.0)

    def suspend(self, lease: "Lease") -> None:
        before = _vram_free_mb()
        if self._health_model() is not None or self._port_open():
            self._unit("stop", self.unit)
            self._wait(False, self.stop_timeout)
            self._wait_port(False, self.stop_timeout)
        if not _wait_freed(lease, 30.0, before):
            raise AdapterError(f"VRAM not released after stopping {self.unit}")

