#!/usr/bin/env python3
"""Verify a running YASAKANI server over its OpenAI-compatible API.

Checks health, text, Japanese, streaming, tool calling, vision, multi-turn,
cancellation and the four thinking-effort levels. Read-only: it never starts,
stops or reconfigures anything. Start the server first:

    systemctl --user start yasakani-serve
"""
from __future__ import annotations

import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

BASE = "http://127.0.0.1:8790"
MODEL = "qwen4-yasakani"
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    started = time.monotonic()
    try:
        detail = fn() or ""
        RESULTS.append((name, True, str(detail)))
        print(f"PASS {name}: {detail}  [{time.monotonic() - started:.1f}s]")
    except Exception as exc:  # noqa: BLE001 - a check must not stop the rest
        RESULTS.append((name, False, str(exc)))
        print(f"FAIL {name}: {exc}")


def post(path: str, body: dict, *, timeout: float = 600.0) -> dict:
    request = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return json.loads(resp.read() or b"{}")


def chat(prompt: str, **kwargs) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": kwargs.pop("max_tokens", 256),
        "stream": False,
        **kwargs,
    }
    return post("/v1/chat/completions", body)


def _png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def health() -> str:
    with urllib.request.urlopen(BASE + "/health", timeout=10) as resp:
        body = json.loads(resp.read())
    if body.get("status") != "ok":
        raise RuntimeError(f"status={body.get('status')}")
    return f"model={body.get('model')} ctx={body.get('max_context_tokens')} parallel={body.get('parallel')}"


def text() -> str:
    body = chat("Reply with the single word: ready.", max_tokens=32, temperature=0.0)
    content = body["choices"][0]["message"].get("content") or ""
    if not content.strip():
        raise RuntimeError("empty answer")
    usage = body.get("usage") or {}
    return f"{content.strip()[:40]!r} completion={usage.get('completion_tokens')}"


def japanese() -> str:
    body = chat("Pythonのリスト内包表記を日本語で1文説明して。", max_tokens=600, temperature=0.7)
    content = body["choices"][0]["message"].get("content") or ""
    kana = sum(1 for ch in content if "ぁ" <= ch <= "ゞ" or "ァ" <= ch <= "ヾ")
    if kana < 5:
        raise RuntimeError(f"few kana in answer: {content[:60]!r}")
    return f"kana={kana} sample={content.strip()[:40]!r}"


def streaming() -> str:
    request = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Count from 1 to 10."}],
                "max_tokens": 120,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    chunks = 0
    text_parts: list[str] = []
    usage = None
    with urllib.request.urlopen(request, timeout=600) as resp:
        for line in resp:
            line = line.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            data = json.loads(payload)
            chunks += 1
            if data.get("usage"):
                usage = data["usage"]
            for choice in data.get("choices") or []:
                text_parts.append((choice.get("delta") or {}).get("content") or "")
    if chunks < 3:
        raise RuntimeError(f"only {chunks} chunks")
    return f"chunks={chunks} tokens={len(''.join(text_parts))} usage={bool(usage)}"


def tools() -> str:
    body = chat(
        "What is the weather in Osaka? Use the tool.",
        max_tokens=256,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        tool_choice="auto",
    )
    message = body["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        raise RuntimeError(f"no tool_calls, content={str(message.get('content'))[:60]!r}")
    return f"name={calls[0]['function']['name']} args={calls[0]['function']['arguments'][:60]}"


def vision() -> str:
    image = base64.b64encode(_png(64, 64, (220, 20, 20))).decode()
    body = post(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What colour is this image? One word."},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image}"},
                        },
                    ],
                }
            ],
            "max_tokens": 64,
            "temperature": 0.0,
        },
    )
    content = (body["choices"][0]["message"].get("content") or "").strip()
    if not content:
        raise RuntimeError("empty answer")
    return f"{content[:40]!r}"


def multi_turn() -> str:
    history = [
        {"role": "user", "content": "My project is called Hikari."},
        {"role": "assistant", "content": "Understood: Hikari."},
        {"role": "user", "content": "What is my project called?"},
    ]
    body = post(
        "/v1/chat/completions",
        {"model": MODEL, "messages": history, "max_tokens": 128, "temperature": 0.0},
    )
    content = body["choices"][0]["message"].get("content") or ""
    if "Hikari" not in content:
        raise RuntimeError(f"{content[:80]!r}")
    return content.strip()[:40]


def cancel() -> str:
    request = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Write 5000 words about nothing."}],
                "max_tokens": 4096,
                "stream": True,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as resp:
        for line in resp:
            if line.startswith(b"data:"):
                break
    time.sleep(1.0)
    health()
    return "closed after the first chunk, server healthy"


def effort_scale() -> str:
    parts = []
    for effort in ("off", "low", "high", "xhigh"):
        body = chat(
            "A train travels 240 km at 80 km/h. How long does it take?",
            max_tokens=768,
            temperature=1.0,
            reasoning_effort=effort,
        )
        usage = body.get("usage") or {}
        message = body["choices"][0]["message"]
        reasoning = message.get("reasoning_content") or ""
        parts.append(
            f"{effort}: reasoning_tokens={usage.get('reasoning_tokens')} "
            f"reasoning_chars={len(reasoning)} completion={usage.get('completion_tokens')}"
        )
    return " | ".join(parts)


def main() -> int:
    check("health", health)
    check("text", text)
    check("japanese", japanese)
    check("streaming", streaming)
    check("tools", tools)
    check("vision", vision)
    check("multi_turn", multi_turn)
    check("cancel", cancel)
    check("effort_scale", effort_scale)
    failed = [name for name, ok, _ in RESULTS if not ok]
    print()
    print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        print("failed:", ", ".join(failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
