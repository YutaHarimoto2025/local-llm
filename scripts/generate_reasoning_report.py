#!/usr/bin/env python3
"""Generate the dark-theme HTML report from measured JSON files."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from local_llm.reasoning.evaluation import evaluate  # noqa: E402

RES = ROOT / "benchmarks" / "results"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def line_chart(series: list[dict], *, width: int = 760, height: int = 300) -> str:
    pad_l, pad_r, pad_t, pad_b = 62, 20, 28, 42
    xs = [p[0] for item in series for p in item["points"]]
    ys = [p[1] for item in series for p in item["points"]]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = 0.0, max(ys) * 1.12
    lx0, lx1 = math.log10(max(xmin, 1)), math.log10(max(xmax, 1))

    def sx(x: float) -> float:
        t = (math.log10(max(x, 1)) - lx0) / (lx1 - lx0) if lx1 > lx0 else 0.5
        return pad_l + t * (width - pad_l - pad_r)

    def sy(y: float) -> float:
        return height - pad_b - (y - ymin) / (ymax - ymin) * (height - pad_t - pad_b)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart">']
    for i in range(5):
        y = ymin + (ymax - ymin) * i / 4
        parts.append(f'<line x1="{pad_l}" y1="{sy(y):.1f}" x2="{width-pad_r}" y2="{sy(y):.1f}" class="grid"/>')
        parts.append(f'<text x="{pad_l-8}" y="{sy(y)+4:.1f}" text-anchor="end" class="axis">{y:.0f}</text>')
    for x in (xmin, xmax):
        parts.append(f'<text x="{sx(x):.1f}" y="{height-pad_b+20}" text-anchor="middle" class="axis">{x:,.0f}</text>')
    colors = ["#85d6bf", "#9eceff", "#f2b880", "#e08cff"]
    for index, item in enumerate(series):
        color = colors[index % len(colors)]
        points = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in item["points"])
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        for x, y in item["points"]:
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{color}"/>')
        parts.append(f'<text x="{pad_l + 8}" y="{pad_t + 14 + index*16}" class="legend" fill="{color}">{item["label"]}</text>')
    parts.append("</svg>")
    return "".join(parts)


def bar_chart(rows: list[dict], *, width: int = 760, height: int = 280) -> str:
    pad_l, pad_r, pad_t, pad_b = 52, 20, 24, 48
    maxv = max(max(r["lm"], r["ya"]) for r in rows) * 1.15
    group = (width - pad_l - pad_r) / len(rows)
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart">']
    for i in range(4):
        y = height - pad_b - (height - pad_t - pad_b) * i / 3
        parts.append(f'<line x1="{pad_l}" y1="{y}" x2="{width-pad_r}" y2="{y}" class="grid"/>')
        parts.append(f'<text x="{pad_l-8}" y="{y+4}" text-anchor="end" class="axis">{maxv*i/3:.0f}</text>')
    for index, row in enumerate(rows):
        base = pad_l + group * index + group * 0.2
        bw = group * 0.25
        for j, (key, color) in enumerate((("lm", "#9eceff"), ("ya", "#85d6bf"))):
            h = (row[key] / maxv) * (height - pad_t - pad_b)
            parts.append(f'<rect x="{base+j*bw:.1f}" y="{height-pad_b-h:.1f}" width="{bw*0.85:.1f}" height="{h:.1f}" fill="{color}"/>')
        parts.append(f'<text x="{base+bw:.1f}" y="{height-pad_b+20}" text-anchor="middle" class="axis">{row["n"]}並列</text>')
    parts.append("</svg>")
    return "".join(parts)


def table(headers: list[str], rows: list[list[object]]) -> str:
    out = ["<table><thead><tr>"] + [f"<th>{h}</th>" for h in headers] + ["</tr></thead><tbody>"]
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def main() -> int:
    phase1 = load(RES / "20261206_phase1_exclusive.json")
    phase2 = load(RES / "20261206_phase2_comparison.json")
    phase4 = load(RES / "20261206_phase4_quality.json")
    metrics = evaluate(ROOT / "benchmarks" / "reasoning_efficiency")["metrics"]

    lm = phase2["prefill_decode"]["lmstudio"]
    ya = phase2["prefill_decode"]["yasakani"]
    prefill_svg = line_chart([
        {"label": "LM Studio Prefill", "points": [(r["prompt_tokens"], r["prefill_tps"]) for r in lm]},
        {"label": "YASAKANI Prefill", "points": [(r["prompt_tokens"], r["prefill_tps"]) for r in ya]},
    ])
    decode_svg = line_chart([
        {"label": "LM Studio Decode", "points": [(r["prompt_tokens"], r["decode_tps"]) for r in lm]},
        {"label": "YASAKANI Decode", "points": [(r["prompt_tokens"], r["decode_tps"]) for r in ya]},
    ])
    concurrent = [
        {"n": r["parallel"], "lm": r["aggregate_tps"], "ya": next(
            y["aggregate_tps"] for y in phase2["concurrent"]["yasakani"] if y["parallel"] == r["parallel"]
        )}
        for r in phase2["concurrent"]["lmstudio"]
    ]
    concurrent_svg = bar_chart(concurrent)

    html = f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>local-llm 推論ベンチマーク報告</title>
<style>
:root{{color-scheme:dark;--bg:#1f2223;--panel:#2a2e30;--text:#eceff1;--muted:#b7bec3;--line:#555;--link:#9eceff;--accent:#85d6bf}}
body{{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,"Noto Sans JP",sans-serif;line-height:1.8}}
main{{max-width:1080px;margin:0 auto;padding:2rem 1rem 4rem}}
h1,h2,h3{{line-height:1.35}} h2{{margin-top:2.5rem;border-bottom:1px solid var(--line);padding-bottom:.3rem}}
a{{color:var(--link)}} code{{background:#363b3e;padding:.1em .3em;border-radius:3px}}
table{{border-collapse:collapse;width:100%;margin:1rem 0;background:var(--panel)}}
th,td{{border:1px solid var(--line);padding:.5rem;text-align:left;vertical-align:top}}
th{{background:#34393c}} .note{{color:var(--muted)}} .good{{color:var(--accent)}} .bad{{color:#ff9b9b}}
.chart{{width:100%;height:auto;background:var(--panel);border:1px solid var(--line);border-radius:6px;margin:.6rem 0}}
.grid{{stroke:#444}} .axis{{fill:var(--muted);font-size:11px}} .legend{{font-size:12px}}
.lead{{border-left:4px solid var(--accent);padding:.8rem 1rem;background:#293a36}}
</style></head><body><main>
<h1>local-llm 推論ベンチマーク報告</h1>
<p class="note">2026-12-06 / LM Studio Qwen4-35B-A3B Q4_K_M と YASAKANI Speed-Light 12GB v2</p>
<p class="lead">YASAKANI は 5060 Ti 単体・単一リクエストで 512K まで動作した。LM Studio は 2GPU・4並列で Prefill が速く、YASAKANI は Decode が速い。現時点で通常運用の設定は変更しない。</p>

<h2>Phase 1: GPU排他制御</h2>
{table(["ケース","結果","実測"],[
 ["LM Studio推論中 → YASAKANI","PASS","YA待機、LM完了後に切替"],
 ["YASAKANI推論中 → LM Studio","PASS","LM待機、YA完了後に切替"],
 ["DRAINING / FIFO","PASS","resident draining=true、後続LMはYAの後"],
 ["複数Agent同時要求","PASS","YASAKANI 3件、常駐最大1"],
 ["キャンセル / 例外","PASS","Cancelled / 接続失敗後にリース解放"],
 ["高優先度GPU計算","PASS","Preempted、計算後に復旧"],
 ["孤立プロセス","PASS","adopt → 後続要求で解放"],
])}
<p class="note">最終連続実行は6/6 PASS。LM Studio は gpu-rm の cgroup 外で起動する必要がある。</p>

<h2>Phase 2: 基本性能</h2>
<h3>Prefill</h3>{prefill_svg}
<h3>Decode</h3>{decode_svg}
<p class="note">LM Studio の値は 2026-12-05/06 の既存測定。YASAKANI は本日実測。プロンプト長は完全一致ではない。</p>
<h3>1–4要求の合計スループット</h3>{concurrent_svg}
<p>YASAKANI は直列処理のため、4要求でも 92.5 tok/s。LM Studio 4並列は 185.6 tok/s で、YASAKANI は LM Studio の並列処理を上回らない。LM Studio 1並列 83.6 tok/s はわずかに上回る。</p>

<h2>Phase 3: 思考ループ検出</h2>
{table(["指標","合成（調整用）","実ログ（最終評価）"],[
 ["注釈区間", "15", "21"],
 ["Recall", "1.0", f'{metrics["recall"]:.3f}'],
 ["Precision", "1.0", "未確定（部分ラベル）"],
 ["F1", "1.0", f'{metrics["f1"]:.3f}'],
 ["正常ログFPR", f'{metrics["false_positive_rate"]:.3f}', "0.0（正常6件）"],
 ["注釈外候補", "0", metrics["partial_candidates"]],
])}
<p>未検出3区間の原因は、記号式の計算、計画類似度の不足、数値アンカーの新規性である。実ログを見て閾値は変更していない。</p>

<h2>Phase 4: 品質・指示・サンプリング</h2>
{table(["バックエンド","Coding","Math","Vision","Tool","Agent"],[
 ["YASAKANI off", "1.0", "1.0", "1.0", "PASS", "PASS 11.5s"],
 ["YASAKANI high", "1.0", "1.0", "1.0", "PASS", "未実施"],
 ["LM Studio（過去）", "1.0", "1.0", "1.0", "未実施", "未実施"],
])}
<h3>指示4条件（YASAKANI high、2ケース×3試行）</h3>
{table(["条件","正答率","ループ率","日本語文字比率","英字比率","自然さ代理"],[
 [r["condition"], r["accuracy"], r["loop_rate"], r["japanese_ratio"], r["mixing_rate"], r["naturalness_proxy"]]
 for r in phase4["instructions"]["rows"]
])}
<h3>サンプリング本評価（2ケース×5試行）</h3>
{table(["設定","正答率","ループ率","平均秒","P95秒","思考トークン","冗長率"],[
 [r["config"], r["accuracy"], r["loop_rate"], r["mean_seconds"], r["p95_seconds"], r["mean_reasoning_tokens"], r["mean_redundant_token_ratio"]]
 for r in phase4["sampling_promising"]["rows"]
])}
<p class="good">暫定候補: T1（temperature 0.85）はループ率0.1、正答率1.0。ただし2ケース×5試行であり、既定値にはしない。</p>
<p class="bad">非推奨の暫定: P4（presence 1.5）と T3（temperature 1.15）は予備実験でループ率0.5。</p>

<h2>ユースケース</h2>
{table(["用途","推奨","理由"],[
 ["長文入力・2GPUを使いたい","LM Studio","Prefillが速く、4並列が使える"],
 ["単一リクエストのDecode重視","YASAKANI","短〜中長文のDecodeが速い"],
 ["512K近い長文","YASAKANI","506,540トークンでneedle正解"],
 ["並列Agent","LM Studio","4並列の合計スループットが高い"],
 ["GPU計算と共存","両方","GPU RMの排他とPreemptedを使用"],
])}

<h2>評価不足</h2>
<ul>
<li>LM Studioの同一セッション比較はCUDA0割当不足で未実施。</li>
<li>Quality 16GB v2、DFlash2/Hybrid Lookup無効化は未実施。</li>
<li>指示・サンプリングは2ケースのみで、Agent作業を代表しない。</li>
<li>実ログのラベルは部分ラベルであり、Precisionは未確定。</li>
<li>YASAKANIのlow/xhighは応答確認のみで、品質比較は未実施。</li>
</ul>

<h2>再現コマンド</h2>
<pre><code>local-llm benchmark --suite reasoning-agent --backend yasakani --effort off
local-llm benchmark --suite reasoning-efficiency --backend yasakani --effort high --sweep instructions --limit 2 --runs 3
local-llm benchmark --suite reasoning-efficiency --backend yasakani --effort high --sweep sampling --limit 2 --runs 1
python3 scripts/verify_phase1_exclusive.py</code></pre>
<p class="note">生データ: benchmarks/results/20261206_phase1_exclusive.json、20261206_phase2_comparison.json、20261206_phase4_quality.json</p>
</main></body></html>"""
    out = RES / "reasoning" / "20261206" / "report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
