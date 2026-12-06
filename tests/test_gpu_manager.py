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
        self.models: set[str] = set()

    def loaded(self) -> set[str]:
        return set(self.models)

    def orphaned(self) -> list[dict[str, object]]:
        return list(getattr(self, "orphans", []))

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

class FakeYasakaniAdapter(FakeAdapter):
    name = "yasakani"


def make_group_manager(used: dict[int, int]) -> tuple[Manager, FakeProvider, FakeAdapter, FakeYasakaniAdapter]:
    from pathlib import Path

    jobs = {
        "lm": JobSpec("lm", 20, True, "lmstudio", (0,), 1, (14000,), model="m",
                     shared=True, group="qwen4", ttl_s=60),
        "ya": JobSpec("ya", 20, True, "yasakani", (0,), 1, (14000,), model="y",
                     shared=True, group="qwen4", ttl_s=60),
    }
    config = Config(Path("/nonexistent.toml"), Path("/nonexistent.sock"), 1.0, jobs)
    provider = FakeProvider(used)
    lm = FakeAdapter(provider)
    ya = FakeYasakaniAdapter(provider)
    manager = Manager(config, provider, {"lmstudio": lm, "yasakani": ya},
                      reservation_grace=100.0)
    return manager, provider, lm, ya


def test_lmstudio_orphan_detection(monkeypatch) -> None:
    from local_llm.gpu_rm import adapters

    adapter = adapters.LmStudioAdapter()
    monkeypatch.setattr(adapter, "_api_loaded", lambda: set())
    monkeypatch.setattr(
        adapters,
        "_lmstudio_servers",
        lambda: [(123, "/home/x/.lmstudio/extensions/llama-server --model m")],
    )
    monkeypatch.setattr(adapters.subprocess, "check_output", lambda *a, **k: "60\n")
    orphans = adapter.orphaned()
    assert orphans and orphans[0]["pid"] == 123
    assert orphans[0]["age_s"] == 60.0


def test_orphaned_backend_is_adopted_then_evicted() -> None:
    manager, provider, lm, _ = make_group_manager({0: 15000})
    lm.orphans = [{"pid": 123, "age_s": 60}]
    manager.poll_external()
    assert any(l["resident"] for l in manager.status()["leases"])
    lease = manager.acquire("ya", timeout=3)
    assert lease.job == "ya"
    assert lm.suspended


def test_equal_priority_peer_is_unloaded_when_idle() -> None:
    manager, provider, lm, _ = make_group_manager({0: 15000})
    lm.models = {"m"}
    manager.poll_external()
    assert any(l["resident"] for l in manager.status()["leases"])
    lease = manager.acquire('ya', timeout=3)
    assert lease.job == "ya"
    assert lm.suspended, "the idle resident model must make room"


def test_equal_priority_peer_is_kept_while_computing() -> None:
    manager, provider, lm, _ = make_group_manager({0: 15000})
    lm.models = {"m"}
    manager.poll_external()
    running = manager.acquire("lm", timeout=2)  # joins the resident, marks it busy
    with pytest.raises(TimeoutError):
        manager.acquire("ya", timeout=0.8)
    assert not lm.suspended
    manager.release(running.id)


def test_idle_ttl_unloads_resident_instance() -> None:
    manager, provider, lm, _ = make_group_manager({0: 15000})
    lm.models = {"m"}
    manager.poll_external()
    manager.tick_idle(now=time.monotonic())
    manager.tick_idle(now=time.monotonic() + 61)
    assert lm.suspended

def test_fifo_keeps_a_waiting_backend_from_starving() -> None:
    manager, provider, lm, _ = make_group_manager({0: 15000})
    lm.models = {"m"}
    manager.poll_external()
    running = manager.acquire("lm", timeout=2)
    granted: dict[str, object] = {}

    def wait_ya() -> None:
        try:
            granted['ya'] = manager.acquire('ya', timeout=10)
        except TimeoutError:
            granted['ya'] = 'timeout'

    thread = threading.Thread(target=wait_ya)
    thread.start()
    time.sleep(0.4)
    # The resident backend must not slip in front of the older peer waiter.
    with pytest.raises(TimeoutError):
        manager.acquire("lm", timeout=0.8)
    manager.release(running.id)
    thread.join(5)
    assert granted.get("ya") not in (None, "timeout")
    assert lm.suspended


def test_draining_is_reported_while_a_peer_waits() -> None:
    manager, provider, lm, _ = make_group_manager({0: 15000})
    lm.models = {"m"}
    manager.poll_external()
    running = manager.acquire("lm", timeout=2)
    thread = threading.Thread(target=lambda: _swallow(lambda: manager.acquire('ya', timeout=1)))
    thread.start()
    time.sleep(0.4)
    resident = [l for l in manager.status()['leases'] if l['resident']][0]
    assert resident['draining'] is True
    assert resident['idle'] is False
    manager.release(running.id)
    thread.join(3)


def _swallow(fn) -> None:
    try:
        fn()
    except TimeoutError:
        pass

def test_cancelled_waiter_leaves_the_queue() -> None:
    manager, provider, lm, _ = make_group_manager({0: 15000})
    lm.models = {"m"}
    manager.poll_external()
    running = manager.acquire("lm", timeout=2)
    box: dict[str, object] = {}

    def run() -> None:
        try:
            manager.acquire('ya', timeout=10, register=lambda w: box.setdefault('waiter', w))
        except RuntimeError as exc:
            box['error'] = str(exc)

    thread = threading.Thread(target=run)
    thread.start()
    time.sleep(0.4)
    assert manager.status()['waiters'], 'the waiter should be queued'
    box['waiter'].cancelled = True  # type: ignore[union-attr]
    thread.join(5)
    assert "cancelled" in str(box.get("error"))
    assert not manager.status()['waiters']
    manager.release(running.id)
