"""Admission control, reservations, preemption and the wait queue."""
from __future__ import annotations

import itertools
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable

from .config import Config, load_config
from .gpus import GpuProvider, GpuSnapshot


@dataclass
class Lease:
    id: str
    job: str
    adapter: str
    priority: int
    preemptible: bool
    gpus: tuple[int, ...]
    vram_mb: dict[int, int]
    model: str | None
    state: str = "reserved"  # reserved -> active
    adopted: bool = False
    shared: bool = False
    hold_reservation: bool = False
    created_at: float = field(default_factory=time.monotonic)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "job": self.job,
            "priority": self.priority,
            "preemptible": self.preemptible,
            "gpus": list(self.gpus),
            "vram_mb": {str(k): v for k, v in self.vram_mb.items()},
            "state": self.state,
            "adopted": self.adopted,
            "age_s": round(time.monotonic() - self.created_at, 1),
        }


@dataclass
class Waiter:
    job: str
    adapter: str
    priority: int
    preemptible: bool
    allowed: tuple[int, ...]
    count: int
    vram_mb: dict[int, int]
    model: str | None
    seq: int = 0
    event: threading.Event = field(default_factory=threading.Event)
    lease: Lease | None = None
    cancelled: bool = False
    shared: bool = False
    hold_reservation: bool = False


class Manager:
    def __init__(
        self,
        config: Config,
        provider: GpuProvider,
        adapters: dict[str, Any],
        reservation_grace: float = 3.0,
    ) -> None:
        self._config = config
        try:
            self._config_mtime = config.path.stat().st_mtime
        except OSError:
            self._config_mtime = 0.0
        self._provider = provider
        self._adapters = adapters
        self._reservation_grace = reservation_grace
        self._lock = threading.RLock()
        self._leases: dict[str, Lease] = {}
        self._waiters: list[Waiter] = []
        self._seq = 0
        self._last_snapshot: dict[int, GpuSnapshot] = {}

    # --- configuration ------------------------------------------------
    @property
    def config(self) -> Config:
        return self._config

    def _maybe_reload(self) -> None:
        try:
            mtime = self._config.path.stat().st_mtime
        except OSError:
            return
        if mtime == self._config_mtime:
            return
        try:
            self._config = load_config(self._config.path)
            self._config_mtime = mtime
        except Exception:
            return  # keep the last good configuration

    # --- inventory ----------------------------------------------------
    def _snapshot(self) -> dict[int, GpuSnapshot]:
        snap = self._provider.snapshot()
        self._last_snapshot = snap
        return snap

    def _pending(self) -> dict[int, int]:
        pending: dict[int, int] = {}
        shared_jobs: set[str] = set()
        for lease in self._leases.values():
            if lease.state != "reserved":
                continue
            if lease.shared:
                if lease.job in shared_jobs:
                    continue
                shared_jobs.add(lease.job)
            for gpu, mb in lease.vram_mb.items():
                pending[gpu] = pending.get(gpu, 0) + mb
        return pending

    def _free(self, snap: dict[int, GpuSnapshot]) -> dict[int, int]:
        pending = self._pending()
        return {i: s.free_mb - pending.get(i, 0) for i, s in snap.items()}

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._maybe_reload()
            snap = self._snapshot()
            pending = self._pending()
            return {
                "gpus": [
                    {
                        "index": i,
                        "total_mb": s.total_mb,
                        "used_mb": s.used_mb,
                        "free_mb": s.free_mb,
                        "pending_mb": pending.get(i, 0),
                    }
                    for i, s in sorted(snap.items())
                ],
                "leases": [l.to_dict() for l in self._leases.values()],
                "waiters": [
                    {"job": w.job, "priority": w.priority, "seq": w.seq}
                    for w in sorted(self._waiters, key=lambda w: (-w.priority, w.seq))
                    if not w.cancelled
                ],
                "config_path": str(self._config.path),
            }

    # --- requests -----------------------------------------------------
    def _resolve(
        self,
        job: str,
        gpus: tuple[int, ...] | None,
        count: int | None,
        vram: int | list[int] | None,
    ) -> Waiter:
        if job not in self._config.jobs:
            raise ValueError(f"unknown job type: {job}")
        spec = self._config.jobs[job]
        allowed = tuple(gpus or spec.gpus)
        n = int(count or spec.gpu_count)
        if not 1 <= n <= len(allowed):
            raise ValueError("invalid gpu_count")

        if vram is None:
            req = {g: (spec.requirement(g) if g in spec.gpus else 0) for g in allowed}
        elif isinstance(vram, int):
            req = {g: vram for g in allowed}
        else:
            values = [int(v) for v in vram]
            if len(values) == 1:
                req = {g: values[0] for g in allowed}
            elif len(values) == len(allowed):
                req = dict(zip(allowed, values))
            elif len(values) == n and len(set(values)) == 1:
                req = {g: values[0] for g in allowed}
            else:
                raise ValueError("vram list must be a single value or match gpus")

        for gpu, mb in req.items():
            if mb <= 0:
                raise ValueError(f"gpu {gpu}: vram must be > 0 (pass --vram)")
        return Waiter(
            job=job,
            adapter=spec.adapter,
            priority=spec.priority,
            preemptible=spec.preemptible,
            allowed=allowed,
            count=n,
            vram_mb=req,
            model=spec.model,
            shared=spec.shared,
            hold_reservation=spec.hold_reservation,
        )

    def acquire(
        self,
        job: str,
        gpus: tuple[int, ...] | None = None,
        count: int | None = None,
        vram: int | list[int] | None = None,
        timeout: float | None = None,
    ) -> Lease:
        with self._lock:
            self._maybe_reload()
            waiter = self._resolve(job, gpus, count, vram)
            self._seq += 1
            waiter.seq = self._seq
            self._waiters.append(waiter)

        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            self.dispatch_once()
            remaining = None if deadline is None else deadline - time.monotonic()
            wait = 0.3 if remaining is None else min(0.3, max(0.0, remaining))
            if waiter.event.wait(wait):
                assert waiter.lease is not None
                return waiter.lease
            if remaining is not None and remaining <= 0:
                with self._lock:
                    if waiter.lease is not None:
                        return waiter.lease
                    waiter.cancelled = True
                    if waiter in self._waiters:
                        self._waiters.remove(waiter)
                raise TimeoutError(f"no capacity for {job}")

    def release(self, lease_id: str) -> None:
        with self._lock:
            self._leases.pop(lease_id, None)
        self.dispatch_once()

    # --- scheduling ---------------------------------------------------
    def dispatch_once(self) -> None:
        victim: Lease | None = None
        with self._lock:
            self._maybe_reload()
            self._activate_reservations()
            free = self._free(self._snapshot())
            ordered = sorted(
                [w for w in self._waiters if not w.cancelled and w.lease is None],
                key=lambda w: (-w.priority, w.seq),
            )
            for waiter in ordered:
                if self._join_shared(waiter):
                    continue
                combo = self._fit(waiter, free)
                if combo is None:
                    continue
                self._grant(waiter, combo)
                for gpu in combo:
                    free[gpu] -= waiter.vram_mb[gpu]

            waiting = [w for w in ordered if w.lease is None]
            if waiting:
                victim = self._pick_victim(waiting[0])

        if victim is not None:
            self._evict(victim)

    def _activate_reservations(self) -> None:
        now = time.monotonic()
        for lease in self._leases.values():
            if lease.hold_reservation:
                continue  # external jobs cannot be observed in nvidia-smi reliably
            if lease.state == "reserved" and now - lease.created_at >= self._reservation_grace:
                lease.state = "active"

    def _fit(self, waiter: Waiter, free: dict[int, int]) -> tuple[int, ...] | None:
        best: tuple[int, tuple[int, ...]] | None = None
        for combo in itertools.combinations(waiter.allowed, waiter.count):
            if all(free.get(gpu, 0) >= waiter.vram_mb[gpu] for gpu in combo):
                slack = min(free[gpu] - waiter.vram_mb[gpu] for gpu in combo)
                if best is None or slack > best[0]:
                    best = (slack, combo)
        return best[1] if best else None

    def _join_shared(self, waiter: Waiter) -> bool:
        """Attach to an already-resident shared instance without new capacity."""
        if not waiter.shared:
            return False
        for lease in list(self._leases.values()):
            if lease.job == waiter.job and lease.shared and lease.state in ("active", "reserved"):
                joined = Lease(
                    id=uuid.uuid4().hex[:12],
                    job=lease.job,
                    adapter=lease.adapter,
                    priority=lease.priority,
                    preemptible=lease.preemptible,
                    gpus=lease.gpus,
                    vram_mb=dict(lease.vram_mb),
                    model=lease.model,
                    state="active",
                    shared=True,
                )
                self._leases[joined.id] = joined
                waiter.lease = joined
                waiter.event.set()
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
                return True
        return False

    def _grant(self, waiter: Waiter, combo: tuple[int, ...]) -> None:
        lease = Lease(
            id=uuid.uuid4().hex[:12],
            job=waiter.job,
            adapter=waiter.adapter,
            priority=waiter.priority,
            preemptible=waiter.preemptible,
            gpus=combo,
            vram_mb={gpu: waiter.vram_mb[gpu] for gpu in combo},
            model=waiter.model,
            shared=waiter.shared,
            hold_reservation=waiter.hold_reservation,
        )
        self._leases[lease.id] = lease
        waiter.lease = lease
        waiter.event.set()
        if waiter in self._waiters:
            self._waiters.remove(waiter)

    def _pick_victim(self, waiter: Waiter) -> Lease | None:
        candidates = [
            lease
            for lease in self._leases.values()
            if lease.preemptible
            and lease.state not in ("evicting", "failed")
            and lease.priority < waiter.priority
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda lease: (lease.priority, lease.created_at))

    def _evict(self, lease: Lease) -> None:
        with self._lock:
            lease.state = "evicting"
        adapter = self._adapters.get(lease.adapter)
        try:
            if adapter is None:
                raise RuntimeError(f"no adapter for {lease.adapter}")
            adapter.suspend(lease)
        except Exception:
            with self._lock:
                lease.state = "failed"
            return
        with self._lock:
            if lease.shared:
                for other in list(self._leases.values()):
                    if other.job == lease.job and other.shared:
                        self._leases.pop(other.id, None)
            else:
                self._leases.pop(lease.id, None)

    # --- external state ----------------------------------------------
    def poll_external(self, loaded_models: set[str]) -> None:
        """Adopt models that LM Studio JIT-loaded without going through us."""
        with self._lock:
            self._maybe_reload()
            specs = {
                spec.model: spec
                for spec in self._config.jobs.values()
                if spec.adapter == "lmstudio" and spec.model
            }
            for model, spec in specs.items():
                managed = any(
                    lease.model == model and lease.adapter == "lmstudio"
                    for lease in self._leases.values()
                )
                if model in loaded_models and not managed:
                    lease_id = f"adopt-{model}"
                    self._leases[lease_id] = Lease(
                        id=lease_id,
                        job=spec.name,
                        adapter="lmstudio",
                        priority=spec.priority,
                        preemptible=spec.preemptible,
                        gpus=spec.gpus,
                        vram_mb={gpu: spec.requirement(gpu) for gpu in spec.gpus},
                        model=model,
                        state="active",
                        adopted=True,
                        shared=spec.shared,
                    )
            for lease in list(self._leases.values()):
                if lease.adopted and lease.model and lease.model not in loaded_models:
                    self._leases.pop(lease.id, None)
