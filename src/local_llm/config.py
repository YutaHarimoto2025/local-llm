"""Runtime settings. Environment wins over the optional TOML file."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(
    os.environ.get("LOCAL_LLM_CONFIG", str(_REPO_ROOT / "configs" / "local-llm.toml"))
).expanduser()

# Qwen4 model card recommendations.
# Thinking: temperature=1.0, top_p=0.95, top_k=20, min_p=0, presence=0, repetition=1.0
# Non-thinking: temperature=0.7, top_p=0.80, top_k=20, min_p=0, presence=1.5, repetition=1.0
SAMPLING: dict[str, dict[str, float]] = {
    "high": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    "off": {
        "temperature": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    },
}

EFFORTS = ("off", "high")


@dataclass(frozen=True)
class Settings:
    base_url: str = "http://127.0.0.1:1234/v1"
    model: str = "qwen4-35b-a3b"
    default_effort: str = "high"
    max_parallel: int = 4
    rm_socket: Path = Path.home() / ".cache" / "gpu-resource-manager" / "rm.sock"
    request_timeout: float = 600.0
    connect_timeout: float = 10.0
    max_output_tokens: int = 8192
    require_gpu_manager: bool = True

    def sampling(self, effort: str) -> dict[str, float]:
        if effort not in SAMPLING:
            raise ValueError(f"effort must be one of {EFFORTS}, got {effort!r}")
        return dict(SAMPLING[effort])


def _from_toml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("rb") as fh:
        return tomllib.load(fh)


def load_settings(path: Path | None = None) -> Settings:
    data = _from_toml(Path(path) if path else DEFAULT_CONFIG)
    section = data.get("local_llm", data)

    def pick(key: str, default: Any) -> Any:
        return os.environ.get(f"LOCAL_LLM_{key.upper()}", section.get(key, default))

    return Settings(
        base_url=str(pick("base_url", "http://127.0.0.1:1234/v1")),
        model=str(pick("model", "qwen4-35b-a3b")),
        default_effort=str(pick("default_effort", "high")),
        max_parallel=int(pick("max_parallel", 4)),
        rm_socket=Path(str(pick("rm_socket", "~/.cache/gpu-resource-manager/rm.sock"))).expanduser(),
        request_timeout=float(pick("request_timeout", 600.0)),
        connect_timeout=float(pick("connect_timeout", 10.0)),
        max_output_tokens=int(pick("max_output_tokens", 8192)),
        require_gpu_manager=bool(pick("require_gpu_manager", True)),
    )
