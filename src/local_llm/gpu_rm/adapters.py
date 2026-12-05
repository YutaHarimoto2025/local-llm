"""Job-type adapters. The manager core stays application agnostic."""
from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .manager import Lease


class AdapterError(RuntimeError):
    pass


class Adapter(Protocol):
    name: str

    def suspend(self, lease: "Lease") -> None: ...
    def resume(self, lease: "Lease") -> None: ...


class ExternalAdapter:
    """For jobs that manage their own GPU memory (GA, cuRobo, training, ...)."""

    name = "external"

    def suspend(self, lease: "Lease") -> None:
        raise AdapterError("external jobs are not preemptible by the manager")

    def resume(self, lease: "Lease") -> None:
        pass


class LmStudioAdapter:
    """Unloads LM Studio models. Reload is JIT, so resume is a no-op."""

    name = "lmstudio"

    def __init__(self) -> None:
        self._lms = shutil.which("lms")

    def _run(self, *args: str) -> None:
        if not self._lms:
            raise AdapterError("lms CLI not found")
        subprocess.run(
            [self._lms, *args], check=True, capture_output=True, text=True, timeout=300
        )

    def loaded_models(self) -> set[str]:
        if not self._lms:
            return set()
        proc = subprocess.run(
            [self._lms, "ps"], capture_output=True, text=True, timeout=60
        )
        if proc.returncode != 0:
            return set()
        models: set[str] = set()
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[2].isupper() and parts[0] != "IDENTIFIER":
                models.add(parts[0])
        return models

    def suspend(self, lease: "Lease") -> None:
        if lease.model:
            self._run("unload", lease.model)

    def resume(self, lease: "Lease") -> None:
        pass
