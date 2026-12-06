"""GPU inventory providers."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Protocol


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


class GpuProvider(Protocol):
    def snapshot(self) -> dict[int, GpuSnapshot]: ...


class NvidiaSmiProvider:
    """Reads actual usage. Reservations are tracked by the manager."""

    def snapshot(self) -> dict[int, GpuSnapshot]:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        snapshots: dict[int, GpuSnapshot] = {}
        for line in out.strip().splitlines():
            index, total, used, free = (int(part.strip()) for part in line.split(","))
            snapshots[index] = GpuSnapshot(index, total, used, free)
        return snapshots
