from __future__ import annotations

from types import SimpleNamespace

from local_llm.gpu_rm.adapters import OriginalAdapter


def adapter(tmp_path) -> OriginalAdapter:
    return OriginalAdapter(
        server=tmp_path / "llama-server",
        model=tmp_path / "model.gguf",
        mmproj=tmp_path / "mmproj.gguf",
        base_url="http://127.0.0.1:8791/v1",
        log_dir=tmp_path,
    )


def test_profiles_prefer_384k_with_four_slots(tmp_path) -> None:
    profiles = adapter(tmp_path).profiles(SimpleNamespace())
    assert profiles[0].name == "384K/4"
    assert profiles[0].context == 393216
    assert profiles[0].parallel == 4
    assert {profile.parallel for profile in profiles if profile.context == 393216} == {2, 3, 4}


def test_command_uses_shared_kv_and_layer_split(tmp_path) -> None:
    command = adapter(tmp_path)._command(
        SimpleNamespace(model="qwen4-35b-a3b"),
        adapter(tmp_path).PROFILES[0],
        tmp_path / "log.txt",
    )
    for flag in ("-kvu", "-fa", "-sm", "layer", "-ts", "0.38,0.62", "-c", "393216", "-np", "4"):
        assert flag in command
    assert command[command.index("-ctk") + 1] == "q4_0"
    assert command[command.index("-a") + 1] == "qwen4-35b-a3b"
