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

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "benchmarks" / "quality" / "cases.json"
BACKEND_ORDER = {"lmstudio": 0, "original": 1, "yasakani": 2}
EFFORT_ORDER = {"off": 0, "high": 1}


def _load(paths: list[Path]) -> list[dict]:
    payloads = []
    for path in paths:
        payload = json.loads(path.read_text())
        if payload.get("case_set", {}).get("suite") != "quality":
            continue
        payloads.append(payload)
    if not payloads:
        raise SystemExit("no quality benchmark payloads found")
    return payloads


def _rows(payloads: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for payload in payloads:
        meta = payload.get("meta") or {}
        for row in payload.get("results") or []:
            if row.get("split") != "final":
                continue
            rows.append({
                **row,
                "backend": meta.get("backend", meta.get("model", "unknown")),
                "model": meta.get("model", "unknown"),
                "source": meta.get("backend", "unknown"),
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


def _config_key(row: dict) -> tuple[str, str, str]:
    return (str(row["backend"]), str(row["model"]), str(row["effort"]))


def _label(key: tuple[str, str, str]) -> str:
    return f"{key[0]}/{key[2]}"


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _case_order() -> list[str]:
    if CASES.exists():
        return [case["id"] for case in json.loads(CASES.read_text())]
    return []


def build_spec(paths: list[Path], *, date: str, slug: str) -> dict:
    payloads = _load(paths)
    rows = _rows(payloads)
    case_set = payloads[0].get("case_set") or {}
    versions = {json.dumps((payload.get("case_set") or {}).get("version")) for payload in payloads}
    hashes = {json.dumps((payload.get("case_set") or {}).get("sha256")) for payload in payloads}
    if len(versions) != 1 or len(hashes) != 1:
        raise SystemExit(f"mixed case sets: versions={versions} hashes={hashes}")
    if case_set.get("n") != 50:
        raise SystemExit(f"expected 50 cases, got {case_set.get('n')}")

    configs = sorted({_config_key(row) for row in rows},
                     key=lambda key: (BACKEND_ORDER.get(key[0], 99), key[1],
                                      EFFORT_ORDER.get(key[2], 99)))
    labels = [_label(key) for key in configs]
    by_key = {(config, row["case"]): row for row in rows for config in [_config_key(row)]}
    order = [case for case in _case_order() if any((config, case) in by_key for config in configs)]
    order += sorted({row["case"] for row in rows} - set(order))
    expected = len(configs) * len(order)
    if len(rows) != expected:
        raise SystemExit(f"incomplete matrix: {len(rows)} rows, expected {expected}")

    meta = {row["case"]: (row.get("domain", ""), row.get("difficulty", "")) for row in rows}
    failures = {config: {row["case"] for row in rows
                         if _config_key(row) == config and not row["ok"]}
                for config in configs}
    failure_count = {case: sum(case in failures[config] for config in configs) for case in order}

    overall = _aggregate(rows, ("backend", "model", "effort"))
    difficulty = _aggregate(rows, ("backend", "model", "effort", "difficulty"))
    domain = _aggregate(rows, ("backend", "model", "effort", "domain"))

    def overall_rows() -> list[list]:
        return [[_label(key), value["n"], value["accuracy"],
                 value["mean_seconds"], value["mean_reasoning_tokens"],
                 value["seconds_per_correct"], value["reasoning_tokens_per_correct"],
                 value["loop_rate"], value["timeout_rate"]]
                for key, value in sorted(overall.items(),
                                         key=lambda item: configs.index(item[0]))]

    def breakdown_rows(data: dict, axis: str) -> list[list]:
        return [[_label(key[:-1]), key[-1], value["n"], value["accuracy"],
                 value["mean_seconds"], value["mean_reasoning_tokens"]]
                for key, value in sorted(data.items(),
                                         key=lambda item: (configs.index(item[0][:-1]), item[0][-1]))]

    heatmap_rows = []
    heatmap_classes = []
    for case in order:
        domain_name, difficulty_name = meta[case]
        row = [case, domain_name, difficulty_name]
        classes = ["", "", ""]
        for config in configs:
            item = by_key[(config, case)]
            row.append("○" if item["ok"] else "×")
            classes.append("good" if item["ok"] else "bad")
        row.append(f"{failure_count[case]}/{len(configs)}")
        classes.append("warn" if failure_count[case] else "")
        heatmap_rows.append(row)
        heatmap_classes.append(classes)

    metric_rows = []
    metric_classes = []
    for case in order:
        row = [case]
        classes = [""]
        for config in configs:
            item = by_key[(config, case)]
            reasoning = int(item.get("reasoning_tokens") or 0)
            row.append(f"{float(item['seconds']):.1f}s / {reasoning}t")
            classes.append("good" if item["ok"] else "bad")
        metric_rows.append(row)
        metric_classes.append(classes)

    pairwise_rows = []
    for left in configs:
        row = [_label(left)]
        for right in configs:
            if left == right:
                row.append("—")
            else:
                common = len(failures[left] & failures[right])
                row.append(f"{common} / {_jaccard(failures[left], failures[right]):.2f}")
        pairwise_rows.append(row)

    complementarity_rows = []
    for backend in sorted({key[0] for key in configs},
                          key=lambda name: BACKEND_ORDER.get(name, 99)):
        off = next((key for key in configs if key[0] == backend and key[2] == "off"), None)
        high = next((key for key in configs if key[0] == backend and key[2] == "high"), None)
        if not off or not high:
            continue
        off_fail, high_fail = failures[off], failures[high]
        both = off_fail & high_fail
        union = off_fail | high_fail
        jaccard = _jaccard(off_fail, high_fail)
        complementarity_rows.append([
            backend, len(off_fail - high_fail), len(high_fail - off_fail), len(both),
            len(union), f"{jaccard:.2f}", f"{1 - jaccard:.2f}",
        ])

    common_rows = [
        [case, meta[case][0], meta[case][1], failure_count[case],
         ", ".join(_label(config) for config in configs if case in failures[config])]
        for case in order if failure_count[case] >= 2
    ]

    headers = ["backend / model / effort", "n", "accuracy", "mean s",
               "reasoning tok", "s per correct", "reasoning tok per correct",
               "loop rate", "timeout rate"]
    return {
        "slug": slug,
        "title": f"品質ベンチマーク（50問 v{case_set.get('version') or 'unknown'}）: {date}",
        "date": date,
        "lead": (
            f"固定した最終50問（v{case_set.get('version') or 'unknown'}）による品質評価です。"
            f"対象は {len(configs)} 構成、総試行 {len(rows)} 回です。"
            "正答率は客観採点のみで、タイムアウト・ループ・不正解を速度平均から除外しています。"
        ),
        "sections": [
            {"heading": "測定条件", "level": 2,
             "body": (
                 "<p>問題セットは固定の50問（Easy 5、Medium 25、Hard 20）。"
                 "難易度・分野の内訳と採点方法は docs/agents/benchmark.md を参照。"
                 "Quick実行は集計対象外です。</p>"
                 f"<p>バージョン: v{case_set.get('version') or 'unknown'}、"
                 f"SHA-256: {case_set.get('sha256') or 'unknown'}</p>"
             )},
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
            {"heading": "ケース別正誤ヒートマップ", "level": 2,
             "table": {"headers": ["case", "domain", "difficulty", *labels, "fails"],
                       "rows": heatmap_rows, "classes": heatmap_classes},
             "note": "○=正解、×=不正解。fails は不正解だった構成数です。"},
            {"heading": "ケース別の推論時間と思考トークン", "level": 2,
             "table": {"headers": ["case", *labels], "rows": metric_rows,
                       "classes": metric_classes},
             "note": "各セルは 秒 / 思考トークン数。思考トークンはバックエンドが返す値、"
                     "または /tokenize で計測した値です。off は 0 になります。"},
            {"heading": "構成間の誤答一致", "level": 2,
             "table": {"headers": ["config", *labels], "rows": pairwise_rows},
             "note": "各セルは 共通誤答数 / Jaccard係数。Jaccard は 0 に近いほど誤答集合が異なります。"},
            {"heading": "off/high の相補性", "level": 2,
             "table": {"headers": ["backend", "offのみ誤答", "highのみ誤答", "両方誤答",
                                   "誤答和集合", "Jaccard", "相補性 (1-Jaccard)"],
                       "rows": complementarity_rows},
             "note": "相補性が 1 に近いほど、off と high が異なる問題を落としています。"},
            {"heading": "共通誤答（2構成以上）", "level": 2,
             "table": {"headers": ["case", "domain", "difficulty", "fails", "configs"],
                       "rows": common_rows},
             "note": "1構成だけが落とした問題はここには含めません。"},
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
