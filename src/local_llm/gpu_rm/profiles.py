"""Backend-agnostic load profiles and VRAM fit checks."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LoadProfile:
    """One loadable configuration offered by a backend adapter."""

    name: str
    context: int
    parallel: int
    need_mb: dict[int, int]
    perf: dict[str, float] = field(default_factory=dict)

    def fits(self, gpus: tuple[int, ...], free: dict[int, int], headroom: dict[int, int]) -> bool:
        return all(
            free.get(gpu, 0) >= self.need_mb.get(gpu, 0) + headroom.get(gpu, 0)
            for gpu in gpus
        )


def feasible(
    profiles: tuple[LoadProfile, ...],
    gpus: tuple[int, ...],
    free: dict[int, int],
    headroom: dict[int, int],
    min_context: int | None = None,
) -> list[LoadProfile]:
    """Return feasible profiles in the adapter's preference order."""
    return [
        profile for profile in profiles
        if (min_context is None or profile.context >= min_context)
        and profile.fits(gpus, free, headroom)
    ]
