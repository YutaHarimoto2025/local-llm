"""OpenCode-based agent benchmark with a sandboxed file-edit task."""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .detector import analyze_reasoning

REPO = Path(__file__).resolve().parents[3]
SANDBOX = REPO / "benchmarks" / "reasoning_efficiency" / "sandbox_repositories" / "vram_config"
INITIAL = '[allocation]\nratio = "0.38/0.62"\n'
SESSION = re.compile(r'"sessionID"\s*:\s*"(ses_[A-Za-z0-9]+)"')
def prompt_for(root: Path) -> str:
    return (
        f"Work only inside {root}. "
        f"Change {root}/configs/model.toml so that the allocation ratio is exactly 0.40/0.60. "
        f"Do not change any file outside {root}. "
        f"Run 'cd {root} && python3 -m pytest -q' and report the result. "
        "Use the file and shell tools; do not ask a question."
    )


def _run(cmd: list[str], cwd: Path, timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def _session_trace(session_id: str) -> tuple[str, str]:
    candidates = sorted(
        (Path.home() / ".local" / "share" / "opencode").glob("opencode-*.db"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for db in candidates:
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            exists = con.execute(
                "select 1 from session_v2 where id=?", (session_id,)
            ).fetchone()
            if not exists:
                con.close()
                continue
            rows = con.execute(
                "select type,data from session_part where session_id=? order by message_id,ordinal",
                (session_id,),
            ).fetchall()
            con.close()
        except sqlite3.Error:
            continue
        reasoning: list[str] = []
        answer: list[str] = []
        for kind, raw in rows:
            data = json.loads(raw)
            text = str(data.get("text") or "")
            if kind == "reasoning":
                reasoning.append(text)
            elif kind == "text":
                answer.append(text)
        if not reasoning and not answer:
            try:
                con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
                for raw, in con.execute(
                    "select data from session_message where session_id=? and type='assistant' order by seq",
                    (session_id,),
                ):
                    data = json.loads(raw)
                    for item in data.get("content") or []:
                        kind = item.get("type")
                        text = str(item.get("text") or "")
                        if kind == "reasoning":
                            reasoning.append(text)
                        elif kind == "text":
                            answer.append(text)
                con.close()
            except sqlite3.Error:
                pass
        return "\n\n".join(reasoning), "\n\n".join(answer)
    return "", ""


def run_agent_case(
    *,
    backend: str,
    model: str,
    variant: str,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Copy the sandbox, run one OpenCode agent session, then score it."""
    binary = shutil.which("opencode")
    if binary is None:
        raise RuntimeError("opencode binary not found")
    (SANDBOX / "configs" / "model.toml").write_text(INITIAL)
    with tempfile.TemporaryDirectory(prefix="local-llm-agent-") as directory:
        root = Path(directory) / "sandbox"
        shutil.copytree(SANDBOX, root)
        command = [
            binary, "run", "--standalone", "--auto",
            "--model", f"{backend}/{model}#{variant}", "--format", "json", prompt_for(root),
        ]
        started = time.monotonic()
        try:
            proc = _run(command, root, timeout)
            stdout = proc.stdout
            stderr = proc.stderr
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = "timeout"
            timed_out = True
        elapsed = time.monotonic() - started

        config = root / "configs" / "model.toml"
        ratio_ok = False
        try:
            import tomllib

            ratio_ok = tomllib.loads(config.read_text())["allocation"]["ratio"] == "0.40/0.60"
        except Exception:
            ratio_ok = False
        tests = _run(["python3", "-m", "pytest", "-q"], root, 60.0)
        tests_ok = tests.returncode == 0
        match = SESSION.search(stdout)
        session_id = match.group(1) if match else ""
        reasoning, answer = _session_trace(session_id) if session_id else ("", "")
        report = analyze_reasoning(
            reasoning,
            answer=answer,
            trace_id=session_id or f"{backend}-agent",
            backend=backend,
            model=model,
            effort=variant,
            finish_reason="timeout" if timed_out else "stop",
        )
        (SANDBOX / "configs" / "model.toml").write_text(INITIAL)
        return {
            "backend": backend,
            "model": model,
            "variant": variant,
            "session_id": session_id,
            "ok": bool(ratio_ok and tests_ok and not timed_out),
            "ratio_ok": ratio_ok,
            "tests_ok": tests_ok,
            "timed_out": timed_out,
            "seconds": round(elapsed, 2),
            "stdout_tail": stdout[-1000:],
            "stderr_tail": stderr[-1000:],
            "test_output": (tests.stdout + tests.stderr)[-1000:],
            "answer": answer[-2000:],
            "reasoning_chars": len(reasoning),
            "report": report.to_dict(),
        }
