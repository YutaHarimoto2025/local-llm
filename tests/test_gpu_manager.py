from __future__ import annotations

import threading
import time

import pytest

from local_llm.gpu_rm.config import Config, JobSpec
from local_llm.gpu_rm.gpus import GpuSnapshot
from local_llm.gpu_rm.manager import Manager


class FakeProvider:
    def __init__(self, used: dict[int, int]) -> None:
        self.used = dict(used)

    def snapshot(self) -> dict[int, GpuSnapshot]:
        return {i: GpuSnapshot(i, 16000, used) for i, used in self.used.items()}


class FakeAdapter:
    name = "lmstudio"

    def __init__(self, provider: FakeProvider) -> None:
        self.provider = provider
        self.suspended: list[str] = []

    def suspend(self, lease) -> None:
        self.suspended.append(lease.id)
        for gpu in lease.gpus:
            self.provider.used[gpu] = max(0, self.provider.used[gpu] - lease.vram_mb[gpu])

    def resume(self, lease) -> None:
        pass


def make_config() -> Config:
    from pathlib import Path

    jobs = {
        "high": JobSpec("high", 100, False, "external", (0,), 1, (12000,)),
        "low": JobSpec("low", 20, True, "lmstudio", (0,), 1, (14000,), model="m"),
        "fixed": JobSpec("fixed", 20, False, "lmstudio", (0,), 1, (14000,), model="fixed-model"),
        "shared": JobSpec("shared", 20, True, "lmstudio", (0,), 1, (14000,), model="m", shared=True),
    }
    return Config(Path("/nonexistent.toml"), Path("/nonexistent.sock"), 1.0, jobs)


def make_manager(used: dict[int, int], grace: float = 0.0) -> tuple[Manager, FakeProvider, FakeAdapter]:
    provider = FakeProvider(used)
    adapter = FakeAdapter(provider)
    manager = Manager(make_config(), provider, {"external": adapter, "lmstudio": adapter},
                      reservation_grace=grace)
    return manager, provider, adapter


def test_admits_when_free() -> None:
    manager, _, _ = make_manager({0: 1000})
    lease = manager.acquire("high", timeout=2)
    assert lease.gpus == (0,)
    assert lease.priority == 100


def test_evicts_lower_priority_preemptible_job() -> None:
    manager, provider, adapter = make_manager({0: 15000})
    manager.poll_external({"m"})  # the low-priority LM Studio model is loaded
    lease = manager.acquire("high", timeout=3)
    assert lease.job == "high"
    assert adapter.suspended, "preemptible job should have been unloaded"


def test_does_not_evict_non_preemptible_job() -> None:
    manager, _, adapter = make_manager({0: 15000})
    manager.poll_external({"fixed-model"})  # adopted as the non-preemptible job
    with pytest.raises(TimeoutError):
        manager.acquire("high", timeout=0.8)
    assert not adapter.suspended


def test_shared_leases_join_one_reservation() -> None:
    manager, _, _ = make_manager({0: 1000}, grace=100.0)
    first = manager.acquire("shared", timeout=2)
    second = manager.acquire("shared", timeout=2)
    assert first.job == second.job == "shared"
    pending = manager.status()["gpus"][0]["pending_mb"]
    assert pending == 14000


def test_higher_priority_is_admitted_first() -> None:
    manager, provider, _ = make_manager({0: 15000})
    results: dict[str, str] = {}

    def ask(job: str) -> None:
        try:
            manager.acquire(job, timeout=5)
            results[job] = "granted"
        except TimeoutError:
            results[job] = "timeout"

    low = threading.Thread(target=ask, args=("low",))
    low.start()
    time.sleep(0.3)
    high = threading.Thread(target=ask, args=("high",))
    high.start()
    time.sleep(0.3)
    provider.used[0] = 1000
    low.join(2)
    high.join(2)
    assert results.get("high") == "granted"
    assert results.get("low") == "timeout" or results.get("low") == "granted"
