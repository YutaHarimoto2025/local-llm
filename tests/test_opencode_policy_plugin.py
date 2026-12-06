from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "integrations" / "opencode" / "qwen4-policy-core.test.mjs"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_policy_plugin_core() -> None:
    result = subprocess.run(
        ["node", "--test", str(SCRIPT)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
