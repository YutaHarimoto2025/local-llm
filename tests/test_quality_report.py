from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import quality_report  # noqa: E402


def _payload(backend: str, effort: str, rows: list[dict]) -> dict:
    return {
        "meta": {"backend": backend, "model": "m", "effort": effort},
        "case_set": {"suite": "quality", "version": "1.1", "sha256": "x", "n": 50},
        "results": rows,
    }


def test_jaccard_bounds() -> None:
    assert quality_report._jaccard(set(), set()) == 1.0
    assert quality_report._jaccard({"a"}, {"b"}) == 0.0
    assert quality_report._jaccard({"a", "b"}, {"b", "c"}) == 1 / 3


def test_build_spec_has_heatmap_and_complementarity(tmp_path) -> None:
    cases = json.loads((ROOT / "benchmarks/quality/cases.json").read_text())
    ids = [case["id"] for case in cases]
    files = []
    for backend, effort, wrong in (
        ("yasakani", "off", {ids[0], ids[1]}),
        ("yasakani", "low", {ids[0]}),
        ("yasakani", "high", {ids[1], ids[2]}),
        ("original", "off", {ids[3]}),
    ):
        rows = []
        for index, case in enumerate(cases):
            rows.append({
                "case": case["id"], "domain": case["domain"],
                "difficulty": case["difficulty"], "split": "final",
                "ok": case["id"] not in wrong, "seconds": 1.0 + index / 100,
                "reasoning_tokens": index, "loop": False, "timed_out": False,
                "effort": effort,
            })
        path = tmp_path / f"{backend}-{effort}.json"
        path.write_text(json.dumps(_payload(backend, effort, rows)))
        files.append(path)

    spec = quality_report.build_spec(files, date="2026-12-07", slug="test")
    headings = [section["heading"] for section in spec["sections"]]
    assert "ケース別正誤ヒートマップ" in headings
    assert "エフォート間の相補性" in headings
    heatmap = next(s for s in spec["sections"] if s["heading"] == "ケース別正誤ヒートマップ")
    assert len(heatmap["table"]["rows"]) == 50
    complement = next(s for s in spec["sections"] if s["heading"] == "エフォート間の相補性")
    pairs = {tuple(row[:2]): row[2:] for row in complement["table"]["rows"]}
    assert len(pairs) == 3
    assert pairs["yasakani/off", "yasakani/high"][:3] == [1, 1, 1]
    assert pairs["yasakani/off", "yasakani/low"][:3] == [1, 0, 1]
    overall = next(s for s in spec["sections"] if s["heading"] == "構成別の総合結果")
    off = next(row for row in overall["table"]["rows"] if row[0] == "yasakani/off")
    assert off[4:6] == [62.25, 1.25]
    assert off[7:9] == ["—", 1.3]
