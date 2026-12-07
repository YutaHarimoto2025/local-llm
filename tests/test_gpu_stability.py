from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from local_llm.gpu_rm.adapters import LmStudioAdapter, OriginalAdapter
from local_llm.gpu_rm.config import Config, JobSpec
from local_llm.gpu_rm.gpus import GpuSnapshot, GpuUnavailable, NvidiaSmiProvider
from local_llm.gpu_rm.manager import Manager


class Provider:
    def __init__(self, used: dict[int, int] | None = None) -> None:
        self.used = used or {0: 0, 1: 0}

    def snapshot(self) -> dict[int, GpuSnapshot]:
        return {i: GpuSnapshot(i, 16000, u) for i, u in self.used.items()}


class UnavailableProvider:
    def snapshot(self) -> dict[int, GpuSnapshot]:
        raise GpuUnavailable("nvidia-smi not ready")


def config() -> Config:
    jobs = {"llm": JobSpec("llm", 20, True, "lmstudio", (0, 1), 2, (1, 1), model="m")}
    return Config(Path("/nonexistent.toml"), Path("/nonexistent.sock"), 1.0, jobs)


def test_loaded_models_does_not_call_lms_when_api_is_down(monkeypatch) -> None:
    adapter = LmStudioAdapter()
    adapter._lms = "/usr/bin/lms"
    monkeypatch.setattr(adapter, "_api_loaded", lambda: None)

    def fail(*args, **kwargs):
        raise AssertionError("lms must not be called from the monitor")

    monkeypatch.setattr(subprocess, "run", fail)
    assert adapter.loaded_models() == set()


def test_nvidia_smi_failure_is_rate_limited(monkeypatch) -> None:
    provider = NvidiaSmiProvider(retry_interval=60)
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise subprocess.CalledProcessError(9, args)

    monkeypatch.setattr(subprocess, "check_output", fail)
    with pytest.raises(GpuUnavailable):
        provider.snapshot()
    with pytest.raises(GpuUnavailable):
        provider.snapshot()
    assert len(calls) == 1


def test_unavailable_gpu_does_not_grant_a_lease() -> None:
    manager = Manager(config(), UnavailableProvider(), {"lmstudio": None}, reservation_grace=0)
    with pytest.raises(TimeoutError):
        manager.acquire("llm", timeout=0.1)
    status = manager.status()
    assert status["gpus"] == []
    assert "nvidia-smi" in status["gpu_error"]


def test_original_effective_includes_parallel(monkeypatch, tmp_path) -> None:
    adapter = OriginalAdapter(server=tmp_path / "s", model=tmp_path / "m",
                              mmproj=tmp_path / "p", log_dir=tmp_path)
    monkeypatch.setattr(adapter, "_props", lambda: {
        "default_generation_settings": {"n_ctx": 393216}, "total_slots": 2,
    })
    assert adapter.effective(None) == "384K/2"
    monkeypatch.setattr(adapter, "_props", lambda: {
        "default_generation_settings": {"n_ctx": 393216}, "total_slots": 4,
    })
    assert adapter.effective(None) == "384K/4"


def test_monitor_does_not_load_models() -> None:
    class MonitorAdapter:
        name = "lmstudio"
        loads = 0

        def loaded(self):
            return set()

        def orphaned(self):
            return []

        def load(self, lease, profile):
            self.loads += 1

    adapter = MonitorAdapter()
    manager = Manager(config(), Provider(), {"lmstudio": adapter}, reservation_grace=0)
    for _ in range(3):
        manager.poll_external()
    assert adapter.loads == 0


def test_nvidia_provider_recovers_after_driver_ready(monkeypatch) -> None:
    provider = NvidiaSmiProvider(retry_interval=0)
    responses = iter([
        subprocess.CalledProcessError(9, "nvidia-smi"),
        "0, 16000, 1000, 15000\n1, 16000, 500, 15500\n",
    ])

    def fake(*args, **kwargs):
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(subprocess, "check_output", fake)
    with pytest.raises(GpuUnavailable):
        provider.snapshot()
    snapshot = provider.snapshot()
    assert snapshot[0].free_mb == 15000


def test_load_uses_effective_context_and_parallel() -> None:
    class EffectiveAdapter:
        name = "lmstudio"

        def loaded(self):
            return {"m"}

        def effective(self, lease):
            return "384K/2"

    manager = Manager(config(), Provider(), {"lmstudio": EffectiveAdapter()}, reservation_grace=0)
    lease = manager.acquire("llm", timeout=2)
    manager.load(lease)
    assert lease.profile == "384K/2"
