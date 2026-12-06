#!/usr/bin/env python3
"""Export OpenCode sessions to local-llm reasoning traces (read-only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from pathlib import Path

DEFAULT_DB = Path.home() / ".local/share/opencode/opencode-local.db"
SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._-]+)")
ASSIGN = re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[=:]\s*[^\s,;]+")


def clean(text: str) -> str:
    text = text.replace(str(Path.home()), "~")
    text = SECRET.sub("[REDACTED]", text)
    return ASSIGN.sub(lambda m: m.group(1) + "=[REDACTED]", text)


def tool_result(part: dict) -> str:
    state = part.get("state") or {}
    pieces = []
    for item in state.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "text":
            pieces.append(str(item.get("text") or ""))
    result = "\n".join(pieces)
    if not result:
        return "sha256:" + hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    return "sha256:" + hashlib.sha256(clean(result).encode()).hexdigest()


def export(db: Path, session_id: str) -> dict:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    row = con.execute(
        "select title,model,tokens_reasoning,tokens_output,time_created,directory "
        "from session_v2 where id=?", (session_id,)
    ).fetchone()
    if row is None:
        raise SystemExit(f"session not found: {session_id}")
    title, model, reasoning_tokens, output_tokens, created, directory = row
    messages = con.execute(
        "select id,type,seq,data from session_message where session_id=? order by seq",
        (session_id,),
    ).fetchall()
    parts: dict[str, list[tuple[str, dict]]] = {}
    for message_id, typ, ordinal, data in con.execute(
        "select message_id,type,ordinal,data from session_part where session_id=? order by message_id,ordinal",
        (session_id,),
    ):
        parts.setdefault(message_id, []).append((typ, json.loads(data)))

    turns = []
    user_prompt = ""
    for message_id, typ, seq, data_raw in messages:
        data = json.loads(data_raw)
        if typ == "user":
            user_prompt = clean(str(data.get("text") or ""))
            continue
        if typ != "assistant":
            continue
        times = data.get("time") or {}
        created_ms = times.get("created")
        completed_ms = times.get("completed") or times.get("streamed")
        reasoning = []
        answer = []
        calls = []
        for part_type, part in parts.get(message_id, []):
            if part_type == "reasoning":
                reasoning.append(clean(str(part.get("text") or "")))
            elif part_type == "text":
                answer.append(clean(str(part.get("text") or "")))
            elif part_type == "tool":
                state = part.get("state") or {}
                calls.append({
                    "name": str(part.get("name") or ""),
                    "arguments": state.get("input") or {},
                    "result": tool_result(part),
                    "ok": state.get("status") == "completed",
                })
        turns.append({
            "reasoning": "\n\n".join(reasoning),
            "answer": "\n\n".join(answer),
            "tool_calls": calls,
            "finish_reason": data.get("finish") or "stop",
            "elapsed_seconds": round((completed_ms - created_ms) / 1000, 3)
            if created_ms and completed_ms else None,
            "metadata": {
                "message_id": message_id,
                "user_prompt": user_prompt[:2000],
                "model": data.get("model"),
            },
        })
    return {
        "trace_id": f"opencode-{session_id[-12:]}",
        "backend": "opencode",
        "model": (model or {}).get("id") if isinstance(model, dict) else model,
        "effort": (model or {}).get("variant") if isinstance(model, dict) else None,
        "turns": turns,
        "metadata": {
            "source": "opencode-local.db",
            "session_id": session_id,
            "title": title,
            "directory": clean(str(directory or "")),
            "created": created,
            "session_reasoning_tokens": reasoning_tokens,
            "session_output_tokens": output_tokens,
            "note": "tool results are hashed; home paths and credentials redacted",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", nargs="+")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/reasoning_efficiency/fixtures/observed_loops"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for session_id in args.session:
        trace = export(args.db, session_id)
        path = args.out / f"real_{session_id[-12:]}.json"
        path.write_text(json.dumps(trace, ensure_ascii=False, indent=1) + "\n")
        print(path, len(trace["turns"]), "turns", sum(len(t["reasoning"]) for t in trace["turns"]), "chars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
