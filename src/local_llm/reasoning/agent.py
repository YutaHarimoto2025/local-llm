"""OpenCode-based agent benchmark with sandboxed tasks."""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from .detector import analyze_reasoning

REPO = Path(__file__).resolve().parents[3]
SANDBOX_ROOT = REPO / "benchmarks" / "reasoning_efficiency" / "sandbox_repositories"
VRAM_SANDBOX = SANDBOX_ROOT / "vram_config"
INITIAL = '[allocation]\nratio = "0.38/0.62"\n'
SESSION = re.compile(r'"sessionID"\s*:\s*"(ses_[A-Za-z0-9]+)"')

VRAM_PROMPT = (
    "Work only inside {root}. "
    "Change {root}/configs/model.toml so that the allocation ratio is exactly 0.40/0.60. "
    "Do not change any file outside {root}. "
    "Run 'cd {root} && python3 -m pytest -q' and report the result. "
    "Use the file and shell tools; do not ask a question."
)
BUGFIX_PROMPT = (
    "Work only inside {root}. The test suite in {root}/tests fails because of a bug in "
    "{root}/scheduler.py. Fix the implementation so that 'cd {root} && python3 -m pytest -q' "
    "passes. Do not modify the tests. Use the file and shell tools; do not ask a question."
)
INVESTIGATION_PROMPT = (
    "Work only inside {root}. Settings are loaded from configs/base.toml and then overridden "
    "by configs/overrides.toml. Determine which file sets client.request_timeout and what the "
    "effective value is after the override. Write exactly one line, '<relative path>=<value>', "
    "to {root}/ANSWER.txt. Use the file tools; do not ask a question."
)
DOCS_PROMPT = (
    "Work only inside {root}. Read {root}/tool/cli.py and create {root}/docs/cli.md. "
    "Document every command-line option in a Markdown table with the columns Option, Default "
    "and Description, followed by one usage example. Use the exact option names. "
    "Use the file tools; do not ask a question."
)


def prompt_for(root: Path) -> str:
    """Backward-compatible prompt for the original vram_config task."""
    return VRAM_PROMPT.format(root=root)


def _run(cmd: list[str], cwd: Path, timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def _pytest_ok(root: Path) -> bool:
    return _run(["python3", "-m", "pytest", "-q"], root, 60.0).returncode == 0


def _validate_vram(root: Path) -> dict[str, bool]:
    import tomllib

    try:
        ratio_ok = tomllib.loads((root / "configs" / "model.toml").read_text())["allocation"]["ratio"] == "0.40/0.60"
    except Exception:
        ratio_ok = False
    return {"ratio_ok": ratio_ok, "tests_ok": _pytest_ok(root)}


def _validate_bugfix(root: Path) -> dict[str, bool]:
    tests_unchanged = (root / "tests" / "test_scheduler.py").read_text() == (
        SANDBOX_ROOT / "bugfix_scheduler" / "tests" / "test_scheduler.py"
    ).read_text()
    return {"tests_ok": _pytest_ok(root), "tests_unchanged": tests_unchanged}


def _validate_investigation(root: Path) -> dict[str, bool]:
    answer = (root / "ANSWER.txt").read_text().strip() if (root / "ANSWER.txt").exists() else ""
    ok = re.fullmatch(r"configs/overrides\.toml\s*=\s*240(?:\.0)?", answer) is not None
    return {"answer_ok": ok}


def _validate_docs(root: Path) -> dict[str, bool]:
    path = root / "docs" / "cli.md"
    if not path.exists():
        return {"docs_ok": False}
    text = path.read_text()
    options = ("--input", "--output", "--workers", "--dry-run")
    has_table = "|" in text and "Option" in text and "Default" in text
    return {
        "docs_ok": all(option in text for option in options) and has_table,
        "defaults_ok": all(value in text for value in ("data.csv", "report.html", "4")),
    }


TASKS: dict[str, dict[str, Any]] = {
    "vram_config": {"sandbox": VRAM_SANDBOX, "prompt": VRAM_PROMPT, "validate": _validate_vram},
    "bugfix_scheduler": {"sandbox": SANDBOX_ROOT / "bugfix_scheduler", "prompt": BUGFIX_PROMPT, "validate": _validate_bugfix},
    "investigation_config": {"sandbox": SANDBOX_ROOT / "investigation_config", "prompt": INVESTIGATION_PROMPT, "validate": _validate_investigation},
    "docs_generation": {"sandbox": SANDBOX_ROOT / "docs_generation", "prompt": DOCS_PROMPT, "validate": _validate_docs},
}


def _session_trace(session_id: str) -> tuple[str, str, dict[str, int]]:
    candidates = sorted(
        (Path.home() / ".local" / "share" / "opencode").glob("opencode-*.db"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for db in candidates:
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            exists = con.execute("select 1 from session_v2 where id=?", (session_id,)).fetchone()
            if not exists:
                con.close()
                continue
            rows = con.execute(
                "select type,data from session_part where session_id=? order by message_id,ordinal",
                (session_id,),
            ).fetchall()
            usage_rows = con.execute(
                "select data from session_message where session_id=? and type='assistant'",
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
                for (raw,) in con.execute(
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
        tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0}
        for (raw,) in usage_rows:
            data = json.loads(raw)
            usage = data.get("tokens") or {}
            tokens["input"] += int(usage.get("input") or 0)
            tokens["output"] += int(usage.get("output") or 0)
            tokens["reasoning"] += int(usage.get("reasoning") or 0)
            tokens["cache_read"] += int((usage.get("cache") or {}).get("read") or 0)
        return "\n\n".join(reasoning), "\n\n".join(answer), {
            **tokens,
            "assistant_messages": len(usage_rows),
            "tool_calls": sum(kind == "tool" for kind, _ in rows),
        }
    return "", "", {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0}


def run_agent_case(
    *,
    backend: str,
    model: str,
    variant: str,
    task: str = "vram_config",
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Copy the task sandbox, run one OpenCode agent session, then score it."""
    if task not in TASKS:
        raise ValueError(f"unknown agent task {task!r}")
    spec = TASKS[task]
    binary = shutil.which("opencode")
    if binary is None:
        raise RuntimeError("opencode binary not found")
    if task == "vram_config":
        (VRAM_SANDBOX / "configs" / "model.toml").write_text(INITIAL)
    with tempfile.TemporaryDirectory(prefix="local-llm-agent-") as directory:
        root = Path(directory) / "sandbox"
        shutil.copytree(spec["sandbox"], root)
        prompt = spec["prompt"].format(root=root)
        command = [
            binary, "run", "--standalone", "--auto",
            "--model", f"{backend}/{model}#{variant}", "--format", "json", prompt,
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

        checks: dict[str, bool] = spec["validate"](root)
        match = SESSION.search(stdout)
        session_id = match.group(1) if match else ""
        reasoning, answer, tokens = _session_trace(session_id) if session_id else (
            "", "", {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0})
        report = analyze_reasoning(
            reasoning,
            answer=answer,
            trace_id=session_id or f"{backend}-{task}",
            backend=backend,
            model=model,
            effort=variant,
            finish_reason="timeout" if timed_out else "stop",
        )
        return {
            "backend": backend,
            "model": model,
            "variant": variant,
            "task": task,
            "session_id": session_id,
            "ok": bool(all(checks.values()) and not timed_out),
            "checks": checks,
            "ratio_ok": checks.get("ratio_ok", False),
            "tests_ok": checks.get("tests_ok", False),
            "timed_out": timed_out,
            "seconds": round(elapsed, 2),
            "tokens": tokens,
            "stdout_tail": stdout[-1000:],
            "stderr_tail": stderr[-1000:],
            "answer": answer[-2000:],
            "reasoning_chars": len(reasoning),
            "report": report.to_dict(),
        }
