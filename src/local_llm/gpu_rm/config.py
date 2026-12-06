"""Configuration loading for the GPU Resource Manager."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = Path(
    os.environ.get("GPU_RM_CONFIG", str(_REPO_ROOT / "configs" / "gpu-rm.toml"))
).expanduser()


class ConfigError(ValueError):
    """Raised when the configuration is invalid."""


@dataclass(frozen=True)
class JobSpec:
    """A job type known to the manager."""

    name: str
    priority: int
    preemptible: bool
    adapter: str
    gpus: tuple[int, ...]
    gpu_count: int
    vram_mb: tuple[int, ...]  # one entry per allowed GPU
    model: str | None = None
    shared: bool = False  # several leases share one resident instance
    hold_reservation: bool = False  # external jobs keep their reservation until release
    group: str | None = None  # jobs of one group never stay resident together
    ttl_s: int | None = None  # unload an idle resident instance after this many seconds

    def requirement(self, gpu: int) -> int:
        return self.vram_mb[self.gpus.index(gpu)]


@dataclass(frozen=True)
class Config:
    path: Path
    socket_path: Path
    poll_interval: float
    jobs: dict[str, JobSpec]


def _vram_tuple(value: Any, gpus: tuple[int, ...], name: str) -> tuple[int, ...]:
    if isinstance(value, int):
        return (value,) * len(gpus)
    if isinstance(value, (list, tuple)) and len(value) == len(gpus):
        return tuple(int(v) for v in value)
    raise ConfigError(f"{name}: vram_mb must be an int or a list matching gpus")


def load_config(path: Path | None = None) -> Config:
    path = Path(path or DEFAULT_PATH).expanduser()
    with path.open("rb") as fh:
        raw = tomllib.load(fh)

    daemon = raw.get("daemon", {})
    jobs: dict[str, JobSpec] = {}
    for name, job in raw.get("jobs", {}).items():
        gpus = tuple(int(g) for g in job.get("gpus", [0]))
        count = int(job.get("gpu_count", 1))
        if not 1 <= count <= len(gpus):
            raise ConfigError(f"{name}: gpu_count must be between 1 and len(gpus)")
        jobs[name] = JobSpec(
            name=name,
            priority=int(job["priority"]),
            preemptible=bool(job.get("preemptible", False)),
            adapter=str(job.get("adapter", "external")),
            gpus=gpus,
            gpu_count=count,
            vram_mb=_vram_tuple(job.get("vram_mb", 0), gpus, name),
            model=job.get("model"),
            shared=bool(job.get("shared", False)),
            hold_reservation=bool(job.get("hold_reservation", False)),
            group=job.get("group"),
            ttl_s=job.get("ttl"),
        )
    if not jobs:
        raise ConfigError(f"{path}: no [jobs.*] entries")
    return Config(
        path=path,
        socket_path=Path(daemon.get("socket", "~/.cache/gpu-resource-manager/rm.sock")).expanduser(),
        poll_interval=float(daemon.get("poll_interval", 1.0)),
        jobs=jobs,
    )
