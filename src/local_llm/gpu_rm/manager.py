"""Admission control, reservations, preemption and the wait queue."""
from __future__ import annotations

import itertools
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .config import Config, load_config
from .gpus import GpuProvider, GpuSnapshot, GpuUnavailable
from .profiles import feasible

_log = logging.getLogger(__name__)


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
    group: str | None = None
    resident: bool = False  # marks the instance that actually holds the VRAM
    releasable: bool = False  # idle, and another job of the group waits for it
    profile: str | None = None  # backend load profile selected for this instance
    min_context: int | None = None  # required context tokens, if the caller knows it
    created_at: float = field(default_factory=time.monotonic)

    def to_dict(self, idle: bool | None = None) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "job": self.job,
            "priority": self.priority,
            "preemptible": self.preemptible,
            "gpus": list(self.gpus),
            "vram_mb": {str(k): v for k, v in self.vram_mb.items()},
            "state": self.state,
            "adopted": self.adopted,
            "shared": self.shared,
            "group": self.group,
            "resident": self.resident,
            "releasable": self.releasable,
            "profile": self.profile,
            "age_s": round(time.monotonic() - self.created_at, 1),
        }
        if idle is not None:
            data["idle"] = idle
        return data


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
    group: str | None = None
    min_context: int | None = None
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
        self._idle_since: dict[str, float] = {}
        self._blocked: set[str] = set()  # jobs whose unload failed
        self._load_locks: dict[str, threading.Lock] = {}  # single-flight loads
        self._profiles: dict[str, str] = {}  # last selected profile per job
        self._gpu_error: str | None = None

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
            try:
                snap = self._snapshot()
            except GpuUnavailable as exc:
                self._gpu_error = str(exc)
                snap = self._last_snapshot
            pending = self._pending()
            busy = self._busy_jobs()
            result = {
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
                "leases": [
                    {
                        **l.to_dict(idle=(not (l.job in busy)) if l.resident else None),
                        "profile": l.profile or self._profiles.get(l.job),
                        "draining": l.resident and bool(self._peer_waiters(l.job)),
                    }
                    for l in self._leases.values()
                ],
                "waiters": [
                    {"job": w.job, "priority": w.priority, "seq": w.seq}
                    for w in sorted(self._waiters, key=lambda w: (-w.priority, w.seq))
                    if not w.cancelled
                ],
                "blocked": sorted(self._blocked),
                "config_path": str(self._config.path),
            }
            if self._gpu_error:
                result["gpu_error"] = self._gpu_error
            return result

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
            group=spec.group,
        )

    def acquire(
        self,
        job: str,
        gpus: tuple[int, ...] | None = None,
        count: int | None = None,
        vram: int | list[int] | None = None,
        timeout: float | None = None,
        register: Callable[[Waiter], None] | None = None,
        min_context: int | None = None,
    ) -> Lease:
        with self._lock:
            self._maybe_reload()
            waiter = self._resolve(job, gpus, count, vram)
            waiter.min_context = min_context
            self._seq += 1
            waiter.seq = self._seq
            self._waiters.append(waiter)

        if register is not None:
            register(waiter)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if waiter.cancelled:
                with self._lock:
                    if waiter in self._waiters:
                        self._waiters.remove(waiter)
                raise RuntimeError(f"{job}: cancelled while waiting for capacity")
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
            lease = self._leases.pop(lease_id, None)
            if lease is not None and not lease.resident:
                if lease.job not in self._busy_jobs():
                    self._idle_since[lease.job] = time.monotonic()
        self.dispatch_once()

    def load(self, lease: Lease) -> None:
        """Let the backend start or load its model while the lease is held.

        Loads are single-flight per job: concurrent requests must not trigger
        two JIT loads of the same model (LM Studio otherwise starts a second
        instance and fails with "unable to allocate CUDA0 buffer").
        """
        adapter = self._adapters.get(lease.adapter)
        if adapter is None:
            raise RuntimeError(f"no adapter for {lease.adapter}")
        with self._lock:
            lock = self._load_locks.setdefault(lease.job, threading.Lock())
        with lock:
            loaded = adapter.loaded()
            if lease.model and lease.model in loaded:
                effective = getattr(adapter, "effective", None)
                lease.profile = (effective(lease) if effective else None) or "existing"
                self._record_profile(lease)
                return
            snapshot = self._snapshot()
            free = {gpu: snapshot[gpu].free_mb for gpu in lease.gpus if gpu in snapshot}
            headroom = getattr(adapter, "HEADROOM_MB", {})
            candidates = feasible(
                adapter.profiles(lease), tuple(lease.gpus), free, headroom,
                lease.min_context,
            )
            if not candidates:
                raise RuntimeError(
                    f"no load profile fits for {lease.job}: free={free} "
                    f"(headroom={headroom})"
                )
            before = dict(free)
            last_error: Exception | None = None
            for profile in candidates:
                _log.warning(
                    "selecting %s for %s (ctx=%s parallel=%s free=%s)",
                    profile.name, lease.job, profile.context, profile.parallel, free,
                )
                try:
                    adapter.load(lease, profile)
                except Exception as exc:  # noqa: BLE001 - fall through to a lower profile
                    last_error = exc
                    _log.warning("%s failed for %s: %s", profile.name, lease.job, exc)
                    try:
                        adapter.unload(lease)
                    except Exception:  # noqa: BLE001 - cleanup is best effort
                        pass
                    self._wait_free(before)
                    continue
                effective = getattr(adapter, "effective", None)
                lease.profile = (effective(lease) if effective else None) or profile.name
                _log.warning("%s loaded for %s (effective=%s)", profile.name, lease.job, lease.profile)
                self._record_profile(lease)
                return
            raise RuntimeError(f"all load profiles failed for {lease.job}: {last_error}")

    def _record_profile(self, lease: Lease) -> None:
        with self._lock:
            if lease.profile:
                self._profiles[lease.job] = lease.profile
            for other in self._leases.values():
                if other.job == lease.job and other.id != lease.id and other.resident:
                    other.profile = lease.profile

    def _wait_free(self, before: dict[int, int], timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                snapshot = self._snapshot()
            except GpuUnavailable:
                time.sleep(0.5)
                continue
            if all(snapshot[gpu].free_mb >= before.get(gpu, 0) - 256 for gpu in before):
                return
            time.sleep(0.5)

    # --- scheduling ---------------------------------------------------
    def dispatch_once(self) -> None:
        victim: Lease | None = None
        with self._lock:
            self._maybe_reload()
            self._activate_reservations()
            try:
                snapshot = self._snapshot()
            except GpuUnavailable as exc:
                self._gpu_error = str(exc)
                return
            self._gpu_error = None
            free = self._free(snapshot)
            ordered = sorted(
                [w for w in self._waiters if not w.cancelled and w.lease is None],
                key=lambda w: (-w.priority, w.seq),
            )
            for waiter in ordered:
                if self._blocked_behind(waiter) or self._group_blocked(waiter):
                    continue
                if self._join_shared(waiter):
                    continue
                if self._group_peer_active(waiter) or self._recent_group_release(waiter):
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
                    min_context=waiter.min_context,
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
            group=waiter.group,
            min_context=waiter.min_context,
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
            and lease.state not in ("evicting", "evicted", "failed")
            and lease.priority < waiter.priority
        ]
        if candidates:
            return min(candidates, key=lambda lease: (lease.priority, lease.created_at))
        if waiter.group is None:
            return None
        # Equal priority: the resident instance of the same group yields only
        # when it is idle, and only because this waiter asks for the VRAM.
        busy = self._busy_jobs()
        peers = [
            lease
            for lease in self._leases.values()
            if lease.resident
            and lease.group == waiter.group
            and lease.job != waiter.job
            and lease.preemptible
            and lease.state not in ("evicting", "evicted", "failed")
            and lease.job not in busy
        ]
        if not peers:
            return None
        victim = min(peers, key=lambda lease: lease.created_at)
        victim.releasable = True
        return victim

    def _peer_waiters(self, job: str, before: int | None = None) -> list[Waiter]:
        """Unsatisfied waiters of the other jobs in this job's exclusive group."""
        spec = self._config.jobs.get(job)
        group = spec.group if spec else None
        if group is None:
            return []
        return [
            w
            for w in self._waiters
            if not w.cancelled
            and w.lease is None
            and w.group == group
            and w.job != job
            and (before is None or w.seq < before)
        ]

    def _group_peer_active(self, waiter: Waiter) -> bool:
        """Do not admit a second model while its exclusive-group peer is live."""
        if waiter.group is None:
            return False
        return any(
            lease.group == waiter.group
            and lease.job != waiter.job
            and lease.state in ("reserved", "active", "evicting")
            for lease in self._leases.values()
        )

    def _recent_group_release(self, waiter: Waiter, seconds: float = 2.0) -> bool:
        """Give a JIT backend a moment to be adopted after its last lease."""
        if waiter.group is None:
            return False
        now = time.monotonic()
        for job in self._config.jobs:
            if job == waiter.job:
                continue
            spec = self._config.jobs[job]
            if spec.group != waiter.group:
                continue
            released = self._idle_since.get(job)
            if released is not None and now - released < seconds:
                return True
        return False

    def _blocked_behind(self, waiter: Waiter) -> bool:
        """FIFO inside a group: an older peer waiter goes first.

        Without this the resident model could keep taking new requests and
        starve the backend that already waits for its VRAM.
        """
        return bool(self._peer_waiters(waiter.job, before=waiter.seq))

    def _group_blocked(self, waiter: Waiter) -> bool:
        """A failed unload freezes its group: no other backend may load."""
        if waiter.group is None:
            return False
        return any(
            self._config.jobs[job].group == waiter.group
            for job in self._blocked
            if job in self._config.jobs
        )

    def _busy_jobs(self) -> set[str]:
        """Jobs with a request in flight (a lease that is not a resident marker)."""
        return {
            lease.job
            for lease in self._leases.values()
            if not lease.resident and lease.state in ("reserved", "active")
        }

    def tick_idle(self, now: float | None = None) -> None:
        """Unload a resident instance that nothing used for its TTL."""
        now = now or time.monotonic()
        victims: list[Lease] = []
        with self._lock:
            busy = self._busy_jobs()
            for lease in self._leases.values():
                if not lease.resident or lease.state != "active":
                    continue
                spec = self._config.jobs.get(lease.job)
                if spec is None or not spec.ttl_s:
                    continue
                if lease.job in busy:
                    self._idle_since.pop(lease.job, None)
                    continue
                since = self._idle_since.setdefault(lease.job, now)
                if now - since >= spec.ttl_s:
                    victims.append(lease)
        for victim in victims:
            self._evict(victim)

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
                self._blocked.add(lease.job)  # no new load until this is gone
            return
        with self._lock:
            if lease.resident:
                lease.state = "evicted"  # poll_external drops it once the model is gone
                lease.releasable = False
            elif lease.shared:
                for other in list(self._leases.values()):
                    if other.job == lease.job and other.shared:
                        self._leases.pop(other.id, None)
            else:
                self._leases.pop(lease.id, None)

    # --- external state ----------------------------------------------
    def poll_external(self, loaded_models: set[str] | None = None) -> None:
        """Adopt models a backend loaded without a lease (JIT load, resident server)."""
        loaded: dict[str, set[str]] = {}
        for name, adapter in self._adapters.items():
            probe = getattr(adapter, "loaded", None)
            if probe is None:
                continue
            try:
                loaded[name] = set(probe())
            except Exception:
                loaded[name] = set()
        if loaded_models is not None:
            loaded["lmstudio"] = set(loaded_models)
        lmstudio = self._adapters.get("lmstudio")
        orphans = getattr(lmstudio, "orphaned", lambda: [])() if lmstudio is not None else []
        with self._lock:
            self._maybe_reload()
            for job in list(self._blocked):
                spec = self._config.jobs.get(job)
                if spec is None:
                    self._blocked.discard(job)
                    continue
                if any(lease.job == job for lease in self._leases.values()):
                    continue
                if spec.model not in loaded.get(spec.adapter, set()):
                    self._blocked.discard(job)
            if orphans:
                spec = next(
                    (job for job in self._config.jobs.values() if job.adapter == "lmstudio"),
                    None,
                )
                if spec is not None and not any(
                    lease.job == spec.name for lease in self._leases.values()
                ):
                    # Keep this adopted lease through the cleanup below; the
                    # API reports no model even though the process holds VRAM.
                    loaded.setdefault("lmstudio", set()).add(spec.model)
                    lease_id = f"adopt-{spec.name}"
                    self._leases[lease_id] = Lease(
                        id=lease_id,
                        job=spec.name,
                        adapter=spec.adapter,
                        priority=spec.priority,
                        preemptible=spec.preemptible,
                        gpus=spec.gpus,
                        vram_mb={gpu: spec.requirement(gpu) for gpu in spec.gpus},
                        model=spec.model,
                        state="active",
                        adopted=True,
                        shared=spec.shared,
                        group=spec.group,
                        resident=True,
                    )
                    adopted = self._leases[lease_id]
                    adapter = self._adapters.get(spec.adapter)
                    adopted.profile = getattr(adapter, "effective", lambda _: None)(adopted)
                    if adopted.profile:
                        self._profiles[spec.name] = adopted.profile
            for spec in self._config.jobs.values():
                models = loaded.get(spec.adapter)
                if models is None or not spec.model or spec.model not in models:
                    continue
                managed = any(
                    lease.model == spec.model and lease.adapter == spec.adapter
                    for lease in self._leases.values()
                )
                if managed:
                    continue
                lease_id = f"adopt-{spec.name}"
                self._leases[lease_id] = Lease(
                    id=lease_id,
                    job=spec.name,
                    adapter=spec.adapter,
                    priority=spec.priority,
                    preemptible=spec.preemptible,
                    gpus=spec.gpus,
                    vram_mb={gpu: spec.requirement(gpu) for gpu in spec.gpus},
                    model=spec.model,
                    state="active",
                    adopted=True,
                    shared=spec.shared,
                    group=spec.group,
                    resident=True,
                )
                adopted = self._leases[lease_id]
                adapter = self._adapters.get(spec.adapter)
                adopted.profile = getattr(adapter, "effective", lambda _: None)(adopted)
                if adopted.profile:
                    self._profiles[spec.name] = adopted.profile
            busy = self._busy_jobs()
            for lease in list(self._leases.values()):
                if not lease.resident or not lease.model:
                    continue
                if lease.model in loaded.get(lease.adapter, set()):
                    continue
                if lease.job in busy:
                    # A request still owns the resident model. Do not drop the
                    # marker just because the API briefly reports "loading".
                    continue
                self._leases.pop(lease.id, None)
                self._blocked.discard(lease.job)
