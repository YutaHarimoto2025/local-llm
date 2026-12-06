# ベンチマーク報告

測定結果は1つの総合報告に章としてまとめます。入口は  index.html  です。

## 構成

-  20261206-local-llm-report.html  : 最新の総合報告。評価キャンペーンごとに1ファイル。
-  archive/  : 統合前の個別報告と旧版。 index.html  から参照は残す。
-  template.html  : 生成器が使う雛形。

## 追加・更新

1. 測定結果の JSON を  benchmarks/results/  に保存する。
2. 総合報告の spec に章を追加する。
3. 生成する。

```bash
python3 scripts/generate_benchmark_report.py /tmp/opencode/spec.json --force
python3 scripts/generate_benchmark_report.py --index
```

- 新しい評価キャンペーンでは slug を変えて新しい総合報告を作る。
- 古い報告や統合前の個別報告は  archive/  へ移す。 index.html  のアーカイブ欄には残る。
- 過去の報告本文は書き換えない。訂正は新しい章または新しい報告として追加する。

## spec の形式

```json
{
  "slug": "20261206-local-llm-report",
  "title": "総合評価",
  "date": "2026-12-06",
  "lead": "結論を1段落で。HTML可。",
  "sections": [
    {"heading": "第1章 性能", "level": 2},
    {"heading": "測定条件", "level": 3, "body": "<p>本文HTML</p>"},
    {"heading": "結果", "level": 3, "table": {"headers": ["列"], "rows": [["値"]]}, "note": "注記"}
  ]
}
```

`level` を省略すると h2。章は h2、節は h3 にする。 `body` はそのまま埋め込まれる。
