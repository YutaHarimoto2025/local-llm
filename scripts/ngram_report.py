#!/usr/bin/env python3
"""Build the ngram-mod comparison report spec from benchmark JSON files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text())


def _ratio(value: float | None, base: float | None) -> str:
    if value is None or base in (None, 0):
        return "—"
    return f"{value / base:.2f}x"


def build_spec(args) -> dict:
    none = _load(args.none)
    mod = _load(args.mod)
    sections: list[dict] = [
        {"heading": "測定条件", "level": 2,
         "body": "<p>feat.hari（未改修llama.cpp）で ngram-mod の有無を同一条件で比較。"
                 "temperature 0、reasoning off。GPU Resource Manager のリースを経由。</p>"},
    ]

    if none and mod:
        sections.append({
            "heading": "TTFT と Prefix Cache", "level": 2,
            "table": {"headers": ["指標", "none", "ngram-mod", "比"], "rows": [
                ["TTFT (s)", none["ttft"]["ttft_s"], mod["ttft"]["ttft_s"],
                 _ratio(mod["ttft"]["ttft_s"], none["ttft"]["ttft_s"])],
                ["Prefix 1回目 prompt_n", none["prefix"]["first_prompt_n"],
                 mod["prefix"]["first_prompt_n"], "—"],
                ["Prefix 2回目 prompt_n", none["prefix"]["second_prompt_n"],
                 mod["prefix"]["second_prompt_n"], "—"],
                ["Prefix cache_n", none["prefix"]["cache_n"], mod["prefix"]["cache_n"], "—"],
                ["Prefix 2回目 wall (s)", none["prefix"]["second_wall_s"],
                 mod["prefix"]["second_wall_s"],
                 _ratio(mod["prefix"]["second_wall_s"], none["prefix"]["second_wall_s"])],
            ]},
            "note": "wall は prefill 時間。TTFT は最初の content/reasoning トークンまで。"})

        parallel_rows = []
        for base_row, mod_row in zip(none["parallel_rows"], mod["parallel_rows"]):
            parallel_rows.append([
                base_row["parallel"], base_row["aggregate_tps"], mod_row["aggregate_tps"],
                _ratio(mod_row["aggregate_tps"], base_row["aggregate_tps"]),
                mod_row["wall_s"],
            ])
        if none.get("parallel_distinct") and mod.get("parallel_distinct"):
            distinct_rows = []
            for base_row, mod_row in zip(none["parallel_distinct"], mod["parallel_distinct"]):
                distinct_rows.append([
                    base_row["parallel"], base_row["aggregate_tps"],
                    mod_row["aggregate_tps"],
                    _ratio(mod_row["aggregate_tps"], base_row["aggregate_tps"]),
                ])
            sections.append({
                "heading": "異なるプロンプトの並列", "level": 2,
                "table": {"headers": ["並列", "none tok/s", "ngram-mod tok/s", "比"],
                          "rows": distinct_rows},
                "note": "同一プロンプトの並列とは別に、異なる4種類のプロンプトを同時投入。"})

        sections.append({
            "heading": "並列性能", "level": 2,
            "table": {"headers": ["並列", "none tok/s", "ngram-mod tok/s", "比", "mod wall s"],
                      "rows": parallel_rows},
            "note": "同一プロンプトを同時に投げ、集計トークン数 / wall time で比較。"})

        task_rows = []
        mod_tasks = {row["name"]: row for row in mod["tasks"]}
        for row in none["tasks"]:
            other = mod_tasks[row["name"]]
            task_rows.append([
                row["name"], "○" if row["ok"] else "×", "○" if other["ok"] else "×",
                row["wall_s"], other["wall_s"], _ratio(other["wall_s"], row["wall_s"]),
                row.get("completion_tokens"), other.get("completion_tokens"),
            ])
        sections.append({
            "heading": "Agentタスクの完了時間", "level": 2,
            "table": {"headers": ["task", "none 正誤", "mod 正誤", "none s", "mod s", "時間比",
                                  "none out tok", "mod out tok"], "rows": task_rows},
            "note": "コードは実行テスト、JSON/XMLは構文と値、Tool Callingは2ターンで検証。"})

        sections += [
            {"heading": "キャンセルとVRAM", "level": 2,
             "table": {"headers": ["項目", "none", "ngram-mod"], "rows": [
                 ["キャンセル後 health", none["cancel"]["health"], mod["cancel"]["health"]],
                 ["キャンセル後 probe", none["cancel"]["probe_ok"], mod["cancel"]["probe_ok"]],
                 ["GPU0 peak MiB", none["peak_vram_mib"].get("0"), mod["peak_vram_mib"].get("0")],
                 ["GPU1 peak MiB", none["peak_vram_mib"].get("1"), mod["peak_vram_mib"].get("1")],
             ]}},
        ]

    context_rows = []
    for name, path in (("384K/4", args.context384), ("448K/4", args.context448),
                       ("448K/1", args.context448_p1), ("512K/4", args.context512),
                       ("512K/1", args.context512_p1)):
        data = _load(path)
        if data is None:
            context_rows.append([name, "未測定", "—", "—"])
        else:
            context_rows.append([name, "成功" if data["ok"] else "失敗",
                                 data.get("load_s", "—"), data.get("vram", "—")])
    sections.append({
        "heading": "コンテキスト拡張", "level": 2,
        "table": {"headers": ["構成", "ロード", "時間 s", "VRAM"], "rows": context_rows},
        "note": "448K/512K は 4並列でのロード可否。失敗時はサーバーログに OOM を記録。"})

    long_rows = []
    for name, none_path, mod_path in (
        ("64K", args.long64_none, args.long64_mod),
        ("128K", args.long128_none, args.long128_mod),
    ):
        n = _load(none_path)
        m = _load(mod_path)
        if n and m:
            long_rows.append([
                name, n["prompt_tokens"],
                "○" if n["ok"] else "×", "○" if m["ok"] else "×",
                round(n["timings"].get("prompt_per_second", 0), 1),
                round(m["timings"].get("prompt_per_second", 0), 1),
            ])
    sections.append({
        "heading": "長コンテキストのneedle回帰", "level": 2,
        "table": {"headers": ["目標", "実prompt tok", "none 正解", "mod 正解",
                              "none prefill tok/s", "mod prefill tok/s"], "rows": long_rows},
        "note": "中央に埋めた4桁コードを回答できるか。Prefillと状態復元の回帰を兼ねる。"})

    quality = _load(args.quality)
    baseline = _load(args.baseline_quality)
    if quality:
        summary = list(quality["summary"].values())[0]
        rows = [["ngram-mod", summary["accuracy"], summary["mean_seconds"],
                 summary["mean_reasoning_tokens"], summary["loop_rate"], summary["timeout_rate"]]]
        if baseline:
            base = list(baseline["summary"].values())[0]
            rows.append(["none (v1.1)", base["accuracy"], base["mean_seconds"],
                         base["mean_reasoning_tokens"], base["loop_rate"], base["timeout_rate"]])
        sections.append({
            "heading": "固定50問の品質回帰", "level": 2,
            "table": {"headers": ["構成", "正答率", "平均秒", "思考tok", "loop率", "timeout率"],
                      "rows": rows},
            "note": "ngram-mod の品質が v1.1 の none から悪化していないかを確認。"})

    mod_vram = mod["peak_vram_mib"] if mod else {}
    none_vram = none["peak_vram_mib"] if none else {}
    extra = {
        gpu: (mod_vram.get(gpu, 0) - none_vram.get(gpu, 0)) for gpu in set(mod_vram) | set(none_vram)
    }
    sections.append({
        "heading": "判断", "level": 2,
        "body": "<p>採択率ではなく、Agentタスクの完了時間、TTFT、並列性能、品質回帰、"
                "追加VRAMで判断します。追加VRAMは "
                + ", ".join(f"GPU{gpu}: {value} MiB" for gpu, value in sorted(extra.items()))
                + "。速度低下が実質的になく、品質が同等なら常時有効化の候補とします。</p>",
    })
    return {
        "slug": args.slug,
        "title": "feat.hari ngram-mod 検証",
        "date": args.date,
        "lead": "ngram-mod の有無を、TTFT、Prefix Cache、並列、Agentタスク、VRAM、"
                "コンテキスト拡張、固定50問の品質で比較します。",
        "sections": sections,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--none", type=Path)
    parser.add_argument("--mod", type=Path)
    parser.add_argument("--quality", type=Path)
    parser.add_argument("--baseline-quality", type=Path)
    parser.add_argument("--long64_none", type=Path)
    parser.add_argument("--long64_mod", type=Path)
    parser.add_argument("--long128_none", type=Path)
    parser.add_argument("--long128_mod", type=Path)
    parser.add_argument("--context384", type=Path)
    parser.add_argument("--context448", type=Path)
    parser.add_argument("--context448_p1", type=Path)
    parser.add_argument("--context512", type=Path)
    parser.add_argument("--context512_p1", type=Path)
    parser.add_argument("--date", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(build_spec(args), ensure_ascii=False, indent=1) + "\n")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
