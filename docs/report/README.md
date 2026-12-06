# ベンチマーク報告

新しい測定結果を出したら、必ず人間向けの HTML 報告を作り、このディレクトリに置きます。
入口は  index.html  です。

## 追加手順

1. 測定結果の JSON を  benchmarks/results/  に保存する。
2. 報告の spec を JSON で書く（下記）。
3. 生成する。

```bash
python3 scripts/generate_benchmark_report.py /tmp/opencode/spec.json
python3 scripts/generate_benchmark_report.py --index
```

- ファイル名は  YYYYMMDD-<slug>.html 。同じ slug は上書きを拒否する。
- 過去の報告は書き換えない。訂正は新しい報告として追加する。
- 生成器は  docs/report/template.html  を使う。配色はテンプレート側で固定されている。

## spec の形式

```json
{
  "slug": "20261206-common-conditions",
  "title": "同一条件での Prefill 比較",
  "date": "2026-12-06",
  "lead": "結論を1段落で。HTML可。",
  "sections": [
    {
      "heading": "見出し",
      "body": "<p>本文HTML</p>",
      "table": {"headers": ["列"], "rows": [["値"]]},
      "note": "注記"
    }
  ]
}
```

`body` はそのまま埋め込まれる。グラフが必要なら SVG を `body` に書く。
