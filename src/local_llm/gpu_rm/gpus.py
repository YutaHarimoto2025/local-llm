"""GPU inventory providers."""
from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import dataclass
from typing import Protocol

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GpuSnapshot:
    index: int
    total_mb: int
    used_mb: int
    reported_free_mb: int | None = None

    @property
    def free_mb(self) -> int:
        # The driver's own figure. It is smaller than total - used by its
        # reserved block, and admission must not overestimate the room.
        if self.reported_free_mb is not None:
            return self.reported_free_mb
        return self.total_mb - self.used_mb


class GpuUnavailable(RuntimeError):
    """The GPU inventory cannot be read right now."""


class GpuProvider(Protocol):
    def snapshot(self) -> dict[int, GpuSnapshot]: ...


class NvidiaSmiProvider:
    """Reads actual usage. Reservations are tracked by the manager."""

    def __init__(self, retry_interval: float = 5.0) -> None:
        self.retry_interval = retry_interval
        self._last_failure = 0.0
        self._last_error = "GPU inventory unavailable"
        self._warned = False

    def snapshot(self) -> dict[int, GpuSnapshot]:
        now = time.monotonic()
        if self._last_failure and now - self._last_failure < self.retry_interval:
            raise GpuUnavailable(self._last_error)
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.total,memory.used,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            self._fail(exc)
            raise GpuUnavailable(self._last_error) from exc

        snapshots: dict[int, GpuSnapshot] = {}
        try:
            for line in out.strip().splitlines():
                index, total, used, free = (int(part.strip()) for part in line.split(","))
                snapshots[index] = GpuSnapshot(index, total, used, free)
        except ValueError as exc:
            self._fail(exc)
            raise GpuUnavailable(self._last_error) from exc
        if not snapshots:
            self._fail("nvidia-smi returned no GPUs")
            raise GpuUnavailable(self._last_error)
        self._last_failure = 0.0
        self._last_error = ""
        self._warned = False
        return snapshots

    def _fail(self, exc: object) -> None:
        self._last_failure = time.monotonic()
        self._last_error = f"{type(exc).__name__}: {exc}"
        if not self._warned:
            _log.warning("GPU inventory unavailable: %s", self._last_error)
            self._warned = True
