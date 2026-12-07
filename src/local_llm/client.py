"""OpenAI-compatible client for the shared Qwen4 instance."""
from __future__ import annotations

import base64
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import Settings, load_settings
from .errors import (
    BackendError,
    Cancelled,
    Preempted,
    ResourceUnavailable,
    UnsupportedFeature,
)
from .gpu import GpuManagerClient
from .models import AskResult, StreamEvent, Usage

ImageInput = str | Path | bytes


def _image_part(image: ImageInput) -> dict[str, Any]:
    if isinstance(image, (str, Path)):
        path = Path(image)
        if path.exists():
            data = path.read_bytes()
            suffix = path.suffix.lstrip(".").lower() or "png"
        else:
            return {"type": "image_url", "image_url": {"url": str(image)}}
    else:
        data, suffix = image, "png"
    encoded = base64.b64encode(data).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/{suffix};base64,{encoded}"}}


class LocalLLMClient:
    def __init__(
        self,
        settings: Settings | None = None,
        gpu_manager: GpuManagerClient | None = None,
        backend: str | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.backend = self.settings.backend(backend)
        self._gpu = gpu_manager or GpuManagerClient(self.settings.rm_socket)

    @property
    def gpu(self) -> GpuManagerClient:
        return self._gpu

    # --- public API ---------------------------------------------------
    @property
    def effort(self) -> str:
        return self.settings.default_effort

    def ask(
        self,
        prompt: str,
        *,
        effort: str | None = None,
        system: str | None = None,
        history: Sequence[dict[str, Any]] | None = None,
        images: Sequence[ImageInput] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
        sampling: dict[str, float] | None = None,
    ) -> AskResult:
        body = self._build_body(
            prompt,
            effort=effort,
            system=system,
            history=history,
            images=images,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=response_format,
            stream=False,
            sampling_overrides=sampling,
        )
        with self._lease(timeout):
            raw = self._post(body, timeout=timeout or self.settings.request_timeout)
        return self._parse(raw, effort or self.settings.default_effort, ttft_s=None, total_s=raw.get("_elapsed", 0.0))

    def stream(
        self,
        prompt: str,
        *,
        effort: str | None = None,
        system: str | None = None,
        history: Sequence[dict[str, Any]] | None = None,
        images: Sequence[ImageInput] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
        sampling: dict[str, float] | None = None,
    ) -> Iterable[StreamEvent]:
        body = self._build_body(
            prompt,
            effort=effort,
            system=system,
            history=history,
            images=images,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=response_format,
            stream=True,
            sampling_overrides=sampling,
        )
        with self._lease(timeout):
            yield from self._stream(body, effort or self.settings.default_effort, timeout, cancel_event)

    def ask_many(
        self,
        prompts: Sequence[str],
        *,
        effort: str | None = None,
        max_parallel: int | None = None,
        **kwargs: Any,
    ) -> list[AskResult | Exception]:
        from .parallel import ask_many

        return ask_many(
            self,
            prompts,
            effort=effort,
            max_parallel=max_parallel or self.backend.max_parallel,
            **kwargs,
        )

    # --- request construction ----------------------------------------
    def _build_body(
        self,
        prompt: str,
        *,
        effort: str | None,
        system: str | None,
        history: Sequence[dict[str, Any]] | None,
        images: Sequence[ImageInput] | None,
        max_tokens: int | None,
        temperature: float | None,
        response_format: dict[str, Any] | None,
        stream: bool,
        sampling_overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        effort = effort or self.settings.default_effort
        if effort not in self.backend.efforts:
            raise UnsupportedFeature(
                f"backend {self.backend.name} supports only {self.backend.efforts}; "
                f"got {effort!r}"
            )
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(dict(message) for message in (history or []))
        if images:
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            content.extend(_image_part(image) for image in images)
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": prompt})

        resolved = self.settings.sampling(effort)
        if sampling_overrides:
            resolved.update({key: float(value) for key, value in sampling_overrides.items() if value is not None})
        if temperature is not None:
            resolved["temperature"] = temperature
        body: dict[str, Any] = {
            "model": self.backend.model,
            "messages": messages,
            "max_tokens": max_tokens or self.settings.max_output_tokens,
            "stream": stream,
            "reasoning_effort": self.backend.effort_value(effort),
            **resolved,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        if response_format:
            body["response_format"] = response_format
        return body

    # --- transport ------------------------------------------------------
    def _lease(self, timeout: float | None):
        if not self.settings.require_gpu_manager:
            return _NullLease()
        # Waiting in the admission queue is normal in a one-resident system;
        # only the request itself carries a shorter timeout.
        wait = timeout or self.settings.request_timeout
        return self._gpu.lease(self.backend.job, timeout=wait, load=self.backend.needs_load)

    def _url(self) -> str:
        return self.backend.base_url.rstrip("/") + "/chat/completions"

    def _post(self, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        payload = json.dumps(body).encode()
        request = urllib.request.Request(
            self._url(), data=payload, headers={"Content-Type": "application/json"}
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:500].decode(errors="replace")
            if exc.code == 400 and "reasoning" in detail:
                raise UnsupportedFeature(detail) from exc
            lowered = detail.lower()
            if exc.code == 400 and any(
                marker in lowered for marker in ("unload", "failed to load", "startup was aborted")
            ):
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if self._gpu.compute_job_active():
                        raise Preempted(f"backend interrupted by a GPU compute job: {detail}") from exc
                    time.sleep(0.2)
            raise BackendError(f"HTTP {exc.code}: {detail}") from exc
        except TimeoutError as exc:
            raise ResourceUnavailable("request timed out") from exc
        except urllib.error.URLError as exc:
            raise BackendError(str(exc)) from exc
        data["_elapsed"] = time.monotonic() - started
        return data

    def _stream(
        self,
        body: dict[str, Any],
        effort: str,
        timeout: float | None,
        cancel_event: threading.Event | None,
    ):
        payload = json.dumps(body).encode()
        request = urllib.request.Request(
            self._url(), data=payload, headers={"Content-Type": "application/json"}
        )
        started = time.monotonic()
        first = None
        first_answer = None
        text: list[str] = []
        reasoning: list[str] = []
        usage = Usage()
        finish_reason = None
        metadata: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.settings.request_timeout) as response:
                for raw_line in response:
                    if cancel_event is not None and cancel_event.is_set():
                        raise Cancelled("request cancelled")
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        break
                    data = json.loads(chunk)
                    if data.get("usage"):
                        usage = Usage.from_api(data["usage"])
                        metadata["usage"] = data["usage"]
                    if isinstance(data.get("timings"), dict):
                        metadata["timings"] = data["timings"]
                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    if delta.get("tool_calls"):
                        metadata["saw_tool_call"] = True
                        if first is None:
                            first = time.monotonic() - started
                    for kind, key, sink in (("reasoning", "reasoning_content", reasoning), ("text", "content", text)):
                        piece = delta.get(key) or ""
                        if piece:
                            if first is None:
                                first = time.monotonic() - started
                            if kind == "text" and first_answer is None:
                                first_answer = time.monotonic() - started
                            sink.append(piece)
                            yield StreamEvent(kind=kind, text=piece)
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:500].decode(errors="replace")
            raise BackendError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, ConnectionError) as exc:
            if self._gpu.compute_job_active():
                raise Preempted("model was unloaded by a higher-priority GPU job") from exc
            raise BackendError(str(exc)) from exc
        total = time.monotonic() - started
        result = AskResult(
            text="".join(text),
            reasoning="".join(reasoning),
            model=self.backend.model,
            effort=effort,
            usage=usage,
            ttft_s=first,
            total_s=total,
            tokens_per_second=(usage.completion_tokens / total) if usage.completion_tokens else None,
            finish_reason=finish_reason,
            raw=metadata,
            first_answer_s=first_answer,
        )
        yield StreamEvent(kind="done", result=result)

    # --- parsing --------------------------------------------------------
    def _parse(self, raw: dict[str, Any], effort: str, ttft_s: float | None, total_s: float) -> AskResult:
        try:
            choice = raw["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError) as exc:
            raise BackendError(f"invalid response: {raw}") from exc
        usage = Usage.from_api(raw.get("usage"))
        return AskResult(
            text=message.get("content") or "",
            reasoning=message.get("reasoning_content") or "",
            model=raw.get("model", self.backend.model),
            effort=effort,
            usage=usage,
            ttft_s=ttft_s,
            total_s=total_s,
            tokens_per_second=(usage.completion_tokens / total_s) if usage.completion_tokens and total_s else None,
            finish_reason=choice.get("finish_reason"),
            raw=raw,
        )


class _NullLease:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None
