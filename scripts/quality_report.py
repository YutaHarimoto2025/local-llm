#!/usr/bin/env python3
"""Build an HTML report spec from quality benchmark JSON files.

Usage:
    python3 scripts/quality_report.py SPEC.json bench-a.json bench-b.json
    python3 scripts/generate_benchmark_report.py SPEC.json

Only rows from the fixed final set are aggregated. Quick smoke runs are
rejected because they are not comparable with a full 50-question run.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def _rows(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        payload = json.loads(path.read_text())
        meta = payload.get("meta") or {}
        for row in payload.get("results") or []:
            if row.get("split") != "final":
                continue
            rows.append({
                **row,
                "backend": meta.get("backend", meta.get("model", "unknown")),
                "model": meta.get("model", "unknown"),
                "source": path.name,
            })
    return rows


def _aggregate(rows: list[dict], keys: tuple[str, ...]) -> dict[tuple, dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key, "") for key in keys)].append(row)
    result: dict[tuple, dict] = {}
    for key, group in groups.items():
        correct = sum(bool(row["ok"]) for row in group)
        seconds = sum(float(row["seconds"]) for row in group)
        reasoning = sum(int(row.get("reasoning_tokens") or 0) for row in group)
        result[key] = {
            "n": len(group),
            "correct": correct,
            "accuracy": round(correct / len(group), 3),
            "mean_seconds": round(statistics.mean(row["seconds"] for row in group), 2),
            "mean_reasoning_tokens": round(reasoning / len(group), 1),
            "seconds_per_correct": round(seconds / correct, 2) if correct else None,
            "reasoning_tokens_per_correct": round(reasoning / correct, 1) if correct else None,
            "loop_rate": round(sum(bool(row.get("loop")) for row in group) / len(group), 3),
            "timeout_rate": round(sum(bool(row.get("timed_out")) for row in group) / len(group), 3),
        }
    return result


def build_spec(paths: list[Path], *, date: str, slug: str) -> dict:
    rows = _rows(paths)
    if not rows:
        raise SystemExit("no final-set rows found")
    overall = _aggregate(rows, ("backend", "model", "effort"))
    difficulty = _aggregate(rows, ("backend", "model", "effort", "difficulty"))
    domain = _aggregate(rows, ("backend", "model", "effort", "domain"))
    configs = sorted(overall)

    def config_label(key: tuple) -> str:
        return " / ".join(str(part) for part in key)

    def overall_rows() -> list[list]:
        return [[config_label(key), value["n"], value["accuracy"],
                 value["mean_seconds"], value["mean_reasoning_tokens"],
                 value["seconds_per_correct"], value["reasoning_tokens_per_correct"],
                 value["loop_rate"], value["timeout_rate"]]
                for key, value in sorted(overall.items())]

    def breakdown_rows(data: dict, axis: str) -> list[list]:
        return [[config_label(key[:-1]), key[-1], value["n"], value["accuracy"],
                 value["mean_seconds"], value["mean_reasoning_tokens"]]
                for key, value in sorted(data.items(), key=lambda item: (item[0][:-1], item[0][-1]))]

    headers = ["backend / model / effort", "n", "accuracy", "mean s",
               "reasoning tok", "s per correct", "reasoning tok per correct",
               "loop rate", "timeout rate"]
    return {
        "slug": slug,
        "title": f"品質ベンチマーク（50問）: {date}",
        "date": date,
        "lead": (
            f"固定した最終50問による品質評価です。対象は {len(configs)} 構成、"
            f"総試行 {len(rows)} 回です。正答率は客観採点のみで、"
            "タイムアウト・ループ・不正解を速度平均から除外しています。"
        ),
        "sections": [
            {"heading": "測定条件", "level": 2,
             "body": "<p>問題セットは固定の50問（Easy 5、Medium 25、Hard 20）。"
                     "難易度・分野の内訳と採点方法は docs/agents/benchmark.md を参照。"
                     "Quick実行は集計対象外です。</p>"},
            {"heading": "構成別の総合結果", "level": 3,
             "table": {"headers": headers, "rows": overall_rows()},
             "note": "s per correct と reasoning tok per correct は正解1問あたりの実効コストです。"},
            {"heading": "難易度別", "level": 3,
             "table": {"headers": ["backend / model / effort", "difficulty", "n", "accuracy",
                                   "mean s", "reasoning tok"],
                       "rows": breakdown_rows(difficulty, "difficulty")}},
            {"heading": "分野別", "level": 3,
             "table": {"headers": ["backend / model / effort", "domain", "n", "accuracy",
                                   "mean s", "reasoning tok"],
                       "rows": breakdown_rows(domain, "domain")}},
            {"heading": "未測定・制約", "level": 3,
             "body": "<p>同一問題セットでもバックエンドの量子化が異なる場合は、"
                     "エンジン差と量子化差を分離できません。最終評価セットを見ながら"
                     "設定を最適化しない原則を維持しています。</p>"},
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", help="output spec JSON")
    parser.add_argument("results", nargs="+", help="bench-*.json files")
    parser.add_argument("--date", required=True)
    parser.add_argument("--slug", required=True)
    args = parser.parse_args()
    spec = build_spec([Path(path) for path in args.results],
                      date=args.date, slug=args.slug)
    Path(args.spec).write_text(json.dumps(spec, ensure_ascii=False, indent=1) + "\n")
    print(args.spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
