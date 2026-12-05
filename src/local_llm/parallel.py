"""Parallel delegation with per-task error isolation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

from .client import LocalLLMClient
from .models import AskResult


def ask_many(
    client: LocalLLMClient,
    prompts: Sequence[str],
    *,
    effort: str | None = None,
    max_parallel: int = 4,
    **kwargs: Any,
) -> list[AskResult | Exception]:
    def run(prompt: str) -> AskResult | Exception:
        try:
            return client.ask(prompt, effort=effort, **kwargs)
        except Exception as exc:  # returned, not raised
            return exc

    with ThreadPoolExecutor(max_workers=max(1, min(max_parallel, len(prompts)))) as pool:
        return list(pool.map(run, prompts))
