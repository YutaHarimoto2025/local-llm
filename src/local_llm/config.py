"""Runtime settings. Environment wins over the optional TOML file."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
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

# Keep sampling fixed across the two thinking efforts.
SAMPLING["low"] = dict(SAMPLING["high"])
EFFORTS = ("off", "low", "high")


@dataclass(frozen=True)
class Backend:
    """One inference backend reachable over an OpenAI-compatible API."""

    name: str
    base_url: str
    model: str
    job: str  # GPU resource manager job type
    max_parallel: int = 1
    context_length: int | None = None
    needs_load: bool = False  # the manager starts/loads it while the lease is held
    efforts: tuple[str, ...] = ("off", "high")

    def effort_value(self, effort: str) -> str:
        """The reasoning effort as the backend spells it."""
        if effort == "off":
            return "none" if self.name == "lmstudio" else "off"
        return effort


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
    default_backend: str = "lmstudio"
    backends: dict[str, "Backend"] = field(default_factory=dict)

    def sampling(self, effort: str) -> dict[str, float]:
        if effort not in SAMPLING:
            raise ValueError(f"effort must be one of {EFFORTS}, got {effort!r}")
        return dict(SAMPLING[effort])

    def backend(self, name: str | None = None) -> "Backend":
        key = name or self.default_backend
        if not self.backends:
            # Settings built by hand (tests, old call sites) mean the LM Studio one.
            return Backend(
                name=key,
                base_url=self.base_url,
                model=self.model,
                job="qwen4",
                max_parallel=self.max_parallel,
            )
        try:
            return self.backends[key]
        except KeyError:
            raise ValueError(
                f"unknown backend {key!r}; configured: {sorted(self.backends)}"
            ) from None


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

    legacy = Backend(
        name="lmstudio",
        base_url=str(pick("base_url", "http://127.0.0.1:1234/v1")),
        model=str(pick("model", "qwen4-35b-a3b")),
        job=str(pick("gpu_job", "qwen4")),
        max_parallel=int(pick("max_parallel", 4)),
        context_length=int(pick("context_length", 393216)),
        efforts=("off", "high"),
    )
    backends: dict[str, Backend] = {legacy.name: legacy}
    for name, raw in (data.get("backends") or {}).items():
        spec = dict(raw)
        prefix = f"LOCAL_LLM_{name.upper().replace('-', '_')}_"
        for key in ("base_url", "model", "job"):
            override = os.environ.get(prefix + key.upper())
            if override:
                spec[key] = override
        backends[name] = Backend(
            name=name,
            base_url=str(spec.get("base_url", legacy.base_url)),
            model=str(spec.get("model", legacy.model)),
            job=str(spec.get("job", legacy.job)),
            max_parallel=int(spec.get("max_parallel", 1)),
            context_length=spec.get("context_length"),
            needs_load=bool(spec.get("needs_load", False)),
            efforts=tuple(spec.get("efforts", legacy.efforts)),
        )

    default_backend = str(pick("default_backend", "lmstudio"))
    if default_backend not in backends:
        raise ValueError(
            f"default_backend {default_backend!r} is not defined; configured: {sorted(backends)}"
        )
    active = backends[default_backend]

    return Settings(
        base_url=active.base_url,
        model=active.model,
        default_effort=str(pick("default_effort", "high")),
        max_parallel=active.max_parallel,
        rm_socket=Path(str(pick("rm_socket", "~/.cache/gpu-resource-manager/rm.sock"))).expanduser(),
        request_timeout=float(pick("request_timeout", 600.0)),
        connect_timeout=float(pick("connect_timeout", 10.0)),
        max_output_tokens=int(pick("max_output_tokens", 8192)),
        require_gpu_manager=str(pick("require_gpu_manager", True)).strip().lower()
        in {"1", "true", "yes", "on"},
        default_backend=default_backend,
        backends=backends,
    )
