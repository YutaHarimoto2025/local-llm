from __future__ import annotations

import threading

import pytest

from local_llm.gpu_rm.config import Config, JobSpec
from local_llm.gpu_rm.gpus import GpuSnapshot
from local_llm.gpu_rm.manager import Manager
from local_llm.gpu_rm.profiles import LoadProfile, feasible


class Provider:
    def __init__(self, used: dict[int, int]) -> None:
        self.used = dict(used)

    def snapshot(self) -> dict[int, GpuSnapshot]:
        return {i: GpuSnapshot(i, 16000, u) for i, u in self.used.items()}


class ProfileAdapter:
    name = "lmstudio"
    HEADROOM_MB = {0: 512, 1: 256}

    def __init__(self, fail: set[str] | None = None) -> None:
        self.loaded_models: set[str] = set()
        self.loads: list[str] = []
        self.unloads = 0
        self.fail = fail or set()
        self.profiles_called = 0

    def loaded(self) -> set[str]:
        return set(self.loaded_models)

    def profiles(self, lease) -> tuple[LoadProfile, ...]:
        self.profiles_called += 1
        return (
            LoadProfile("big", 393216, 4, {0: 14000, 1: 14000}),
            LoadProfile("small", 262144, 2, {0: 10000, 1: 10000}),
        )

    def load(self, lease, profile: LoadProfile) -> None:
        self.loads.append(profile.name)
        if profile.name in self.fail:
            raise RuntimeError("boom")
        self.loaded_models.add(lease.model or "")

    def unload(self, lease) -> None:
        self.unloads += 1
        self.loaded_models.clear()

    def suspend(self, lease) -> None:
        self.unload(lease)


def config() -> Config:
    from pathlib import Path

    jobs = {"llm": JobSpec("llm", 20, True, "lmstudio", (0, 1), 2, (1, 1), model="m")}
    return Config(Path("/nonexistent.toml"), Path("/nonexistent.sock"), 1.0, jobs)


def manager(used: dict[int, int], adapter: ProfileAdapter) -> Manager:
    return Manager(config(), Provider(used), {"lmstudio": adapter}, reservation_grace=0.0)


def test_feasible_keeps_adapter_order_and_headroom() -> None:
    profiles = (
        LoadProfile("big", 393216, 4, {0: 14000, 1: 14000}),
        LoadProfile("small", 262144, 2, {0: 10000, 1: 10000}),
    )
    free = {0: 14400, 1: 14200}
    assert [p.name for p in feasible(profiles, (0, 1), free, {0: 512, 1: 256})] == ["small"]


def test_load_picks_highest_feasible_profile() -> None:
    adapter = ProfileAdapter()
    mgr = manager({0: 1000, 1: 1000}, adapter)
    lease = mgr.acquire("llm", timeout=2)
    mgr.load(lease)
    assert lease.profile == "big"
    assert adapter.loads == ["big"]


def test_load_falls_back_and_releases_before_retry() -> None:
    adapter = ProfileAdapter(fail={"big"})
    mgr = manager({0: 1000, 1: 1000}, adapter)
    lease = mgr.acquire("llm", timeout=2)
    mgr.load(lease)
    assert lease.profile == "small"
    assert adapter.loads == ["big", "small"]
    assert adapter.unloads == 1


def test_load_skips_when_backend_already_loaded() -> None:
    adapter = ProfileAdapter()
    adapter.loaded_models.add("m")
    mgr = manager({0: 1000, 1: 1000}, adapter)
    lease = mgr.acquire("llm", timeout=2)
    mgr.load(lease)
    assert lease.profile == "existing"
    assert adapter.loads == []


def test_concurrent_loads_are_single_flight() -> None:
    adapter = ProfileAdapter()
    mgr = manager({0: 1000, 1: 1000}, adapter)
    leases = [mgr.acquire("llm", timeout=2) for _ in range(4)]
    threads = [threading.Thread(target=mgr.load, args=(lease,)) for lease in leases]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert adapter.loads == ["big"]
    assert all(lease.profile in {"big", "existing"} for lease in leases)
