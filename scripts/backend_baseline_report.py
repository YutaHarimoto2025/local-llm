#!/usr/bin/env python3
"""Generate an HTML report spec from benchmark_decode_common.py results."""
from __future__ import annotations

import argparse
import html
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

from quality_report import build_spec as build_quality_spec

_REPORT_DIR = Path(__file__).resolve().parents[1] / "docs" / "report"
_LABELS = {"lmstudio": "LM Studio", "yasakani": "YASAKANI", "original": "未改修 feat.hari"}
_COLORS = ("#79c0ff", "#ffa657", "#7ee787", "#d2a8ff")


def _stats(values: list[float | None]) -> str:
    valid = [value for value in values if value is not None]
    if not valid:
        return "取得不可"
    spread = f"{statistics.stdev(valid):.3g}" if len(valid) > 1 else "—"
    return f"{statistics.mean(valid):.3g} / {statistics.median(valid):.3g} / {spread} / {len(valid)}"


def _ratio(a: float | None, b: float | None) -> float | None:
    return a / b if a is not None and b is not None and b > 0 else None


def _graph(points: dict[str, list[tuple[int, float]]], label: str) -> str:
    lengths = sorted({length for rows in points.values() for length, _ in rows})
    if not lengths:
        return ""
    maximum = max(value for rows in points.values() for _, value in rows)
    x = {length: 62 + index * 550 / max(len(lengths) - 1, 1) for index, length in enumerate(lengths)}
    ticks = "".join(f'<text x="{x[n]}" y="199" text-anchor="middle">{n // 1024}K</text>' for n in lengths)
    series = []
    for i, (backend, rows) in enumerate(points.items()):
        color = _COLORS[i % len(_COLORS)]
        coordinates = [(x[n], 172 - 142 * v / max(maximum, 1e-9)) for n, v in sorted(rows)]
        path = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in coordinates)
        circles = "".join(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="{color}"/>'
                          for cx, cy in coordinates)
        series.append(f'<polyline points="{path}" fill="none" stroke="{color}"/>{circles}'
                      f'<text x="{62 + 140 * i}" y="222" fill="{color}">{html.escape(backend)}</text>')
    return (
        f'<svg viewBox="0 0 680 235" role="img" aria-label="{html.escape(label)}" '
        'style="display:block;width:100%;max-width:850px;color:#c9d1d9">'
        f'<g font-size="12" fill="currentColor"><text x="62" y="16">{html.escape(label)}</text>'
        f'<text x="8" y="34">{maximum:.3g}</text><text x="42" y="176">0</text>'
        '<path d="M62 30 V172 H625" fill="none" stroke="currentColor"/>'
        f'{ticks}{"".join(series)}</g></svg>'
    )


def _sections(path: Path) -> list[dict]:
    raw = json.loads(path.read_text())
    meta = raw["meta"]
    mode, parallel = meta["mode"], meta["submitted_parallel"]
    source = html.escape(os.path.relpath(path.resolve(), _REPORT_DIR))
    sections = [{
        "heading": f"{mode}：同時送信 {parallel} 件",
        "body": f'<p>測定日: {html.escape(meta["timestamp"])}。<a href="{source}">生データ</a>。'
                f'エフォート {html.escape(meta["effort"])}、出力上限 {int(meta["max_tokens"])}、'
                f'seed {int(meta["seed"])}、各条件 {int(meta["runs"])} 試行。</p>',
    }]
    profiles, rows, resources, cache = [], [], [], []
    graph_labels = ("Prefill (tok/s)", "Decode (tok/s)", "TTFT (秒)")
    points = {name: defaultdict(list) for name in graph_labels}
    for backend, profile in raw["backends"].items():
        label = _LABELS.get(backend, backend)
        slots = profile.get("configured_slots")
        status = profile.get("calibration", {}).get("error") or profile.get("error") or "—"
        profiles.append([label, profile.get("quantization"), profile.get("requested_context_tokens"),
                         profile.get("api_context_tokens") or "未取得", slots or "未取得",
                         round(profile["admission_s"], 3), status])
        groups = defaultdict(list)
        for trial in profile["trials"]:
            groups[trial["target_tokens"]].append(trial)
        for target, trials in groups.items():
            initial = [trial["conditions"]["initial"] for trial in trials if "conditions" in trial]
            requests = [request for group in initial for request in group["requests"]]
            if not requests:
                rows.append([label, target or "上限付近", "実効上限を超えるため未実施", *(["—"] * 9)])
                continue
            native = [row.get("timings", {}) for row in requests]
            series = [
                [row.get("prompt_per_second") for row in native],
                [row.get("predicted_per_second") for row in native],
                [row.get("ttft_s") for row in requests],
            ]
            client_decode = [
                _ratio(row["completion_tokens"] - 1, row["api_s"] - row["ttft_s"])
                if (row.get("completion_tokens") or 0) > 1 and row.get("ttft_s") is not None else None
                for row in requests
            ]
            rows.append([
                label, target or "上限付近", _stats([row.get("prompt_tokens") for row in requests]),
                *[_stats(values) for values in series],
                _stats(client_decode), _stats([row.get("first_answer_s") for row in requests]),
                _stats([row.get("wall_s") for row in requests]),
                _stats([row.get("aggregate_tok_s") for row in initial]),
                sum(row.get("finish_reason") == "length" for row in requests),
                sum("error" in row or not row.get("finish_reason") for row in requests),
            ])
            samples = [sample for group in initial for sample in group.get("samples", [])]
            peak_gpu = {gpu: max((info["used"] for sample in samples
                                 if (info := sample["gpu"].get(gpu)) and info.get("used") is not None),
                                default="取得不可")
                        for gpu in ("0", "1")}
            resources.append([
                label, target or "上限付近", peak_gpu["0"], peak_gpu["1"],
                max((sample["host_used_gib"] for sample in samples), default="取得不可"),
                _stats([sample.get("host_cpu_percent") for sample in samples]),
            ])
            if isinstance(target, int):
                for name, values in zip(graph_labels, series):
                    valid = [value for value in values if value is not None]
                    if valid:
                        points[name][label].append((target, statistics.median(valid)))
            for name in dict.fromkeys(name for trial in trials for name in trial.get("conditions", {})
                                      if name != "initial"):
                pairs = [(trial["conditions"]["initial"]["requests"][0], trial["conditions"][name]["requests"][0])
                         for trial in trials if name in trial.get("conditions", {})]
                cache.append([
                    label, target or "上限付近", name,
                    _stats([a.get("ttft_s") for a, _ in pairs]),
                    _stats([b.get("ttft_s") for _, b in pairs]),
                    _stats([_ratio(a.get("ttft_s"), b.get("ttft_s")) for a, b in pairs])
                    if name != "second_turn" else "—",
                    _stats([_ratio(a.get("timings", {}).get("prompt_ms"), b.get("timings", {}).get("prompt_ms"))
                            for a, b in pairs]) if name != "second_turn" else "—",
                    _stats([_ratio(a.get("wall_s"), b.get("wall_s")) for a, b in pairs])
                    if name != "second_turn" else "—",
                    _stats([b.get("cached_tokens") for _, b in pairs]),
                    _stats([b.get("timings", {}).get("prompt_n") for _, b in pairs]),
                ])
    sections.extend([
        {"heading": "ロード時の構成", "level": 3,
         "table": {"headers": ["構成", "量子化", "設定上限", "API 上限", "設定スロット",
                               "受付・準備の所要秒", "状態"], "rows": profiles},
         "note": "受付・準備の所要時間には GPU RM の待機や切替が含まれます。"
                 "YASAKANI の複数同時送信は直列キュー処理です。"},
        {"heading": "推論速度", "level": 3,
         "table": {"headers": ["構成", "目標入力", "実入力", "Prefill tok/s", "Decode tok/s", "TTFT 秒",
                               "クライアント計時の Decode tok/s", "最初の回答までの秒数",
                               "完了秒", "集計 tok/s", "出力上限に到達した件数", "失敗件数"], "rows": rows},
         "note": "統計は平均 / 中央値 / 標準偏差 / 取得件数の順です。"
                 "Prefill と Decode はエンジンが返した値です。クライアント計時の Decode は"
                 "最初のトークン以後の生成数と応答時間から求めた概算です。"},
        {"body": "".join(_graph(series, label) for label, series in points.items())},
        {"heading": "測定中の資源使用量", "level": 3,
         "table": {"headers": ["構成", "目標入力", "GPU0 ピーク MiB", "GPU1 ピーク MiB",
                               "ホスト RAM ピーク GiB", "ホスト CPU 利用率 %"], "rows": resources},
         "note": "GPU と RAM はデスクトップなどを含むシステム全体の使用量です。"},
    ])
    if cache:
        sections.append({
            "heading": "Prefix Cache", "level": 3,
            "table": {"headers": ["構成", "目標入力", "再送条件", "初回 TTFT 秒", "再送 TTFT 秒",
                                  "TTFT 倍率", "Prefill 倍率", "完了時間の倍率", "再利用トークン",
                                  "実計算トークン"], "rows": cache},
            "note": "各試行で初回の時間を再送時の時間で割っています。初回にも短い共通部分が再利用される場合があります。"
                    "2ターン目は履歴が増えるため、同一入力に対する倍率は掲載しません。",
        })
    return sections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--quality", type=Path, nargs="+",
                        help="full quality result files from the same campaign")
    parser.add_argument("--agent", type=Path, help="Agent task results from the same campaign")
    parser.add_argument("--date", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--title", default="LM Studio・YASAKANI・feat.hari の共通性能測定")
    args = parser.parse_args()
    sections = [section for path in args.results for section in _sections(path)]
    if args.quality:
        quality = build_quality_spec(args.quality, date=args.date, slug=args.slug)
        sections.append({"heading": "品質50問", "body": f"<p>{quality['lead']}</p>"})
        sections.extend(quality["sections"])
    if args.agent:
        agent = json.loads(args.agent.read_text())
        original_high = [row["tokens"].get("reasoning") for row in agent["results"]
                         if row["backend"] == "original" and row["variant"] == "high"]
        effort_note = (
            "feat.hari/high は今回の Agent 経路で思考トークンが記録されず、"
            "high が実効設定として適用されたかは確認できていません。"
            if original_high and all(value == 0 for value in original_high) else ""
        )
        sections.append({
            "heading": "Agent タスク",
            "table": {
                "headers": ["構成", "タスク", "結果", "処理秒", "LLM 応答数", "記録されたツール呼び出し数",
                            "キャッシュ済み入力トークン", "思考トークン"],
                "rows": [
                    [f"{row['backend']}/{row['variant']}", row["task"], "成功" if row["ok"] else "失敗",
                     row["seconds"] if row.get("seconds") is not None else "取得不可",
                     row["tokens"].get("assistant_messages", "取得不可"),
                     row["tokens"].get("tool_calls", "取得不可"),
                     row["tokens"].get("cache_read", "取得不可"),
                     row["tokens"].get("reasoning", "取得不可")]
                    for row in agent["results"]
                ],
            },
            "note": "ツール呼び出し数は保存されたトレース上の件数です。実行回数との一致は未検証です。"
                    + effort_note,
        })
    spec = {
        "slug": args.slug, "date": args.date,
        "title": args.title,
        "lead": "同じ入力を送った各バックエンドの実測値です。"
                "YASAKANI は量子化が異なるため、エンジンによる差と量子化による差は分離できません。"
                "上限付近の測定は入力を送って生成が完了したことを示します。入力内の情報を取り出せるかは別の評価です。",
        "sections": sections,
    }
    with args.spec.open("x") as output:
        json.dump(spec, output, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
