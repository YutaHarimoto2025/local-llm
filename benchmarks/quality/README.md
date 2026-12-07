# 品質ベンチマーク 50問

固定した最終評価セットです。設定調整には使わず、機能採用の判断とバックエンド比較に使います。
調整用の問題は dev/cases.json に分離しています。

## 構成

| 分野 | 問題数 | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| 数学・数値計算 | 12 | 2 | 6 | 4 |
| アルゴリズム・組合せ最適化 | 12 | 1 | 6 | 5 |
| コーディング・コード読解 | 10 | 2 | 5 | 3 |
| 物理・力学系・制御・ロボティクス | 8 | 0 | 4 | 4 |
| 確率・統計・機械学習 | 5 | 0 | 3 | 2 |
| 計算量理論・暗号 | 3 | 0 | 1 | 2 |
| **合計** | **50** | **5** | **25** | **20** |

バージョン: v1.1（2026-12-07）

最終セットの SHA-256:

    5247f819f90034e361737f7c3f135f13245697cc39c0b270b2cd7f80294bbc3f  cases.json

変更した場合はこの値を更新し、変更理由を記録します。Easy 5問は既存の回帰問題から選んだものです。
既存の benchmarks/math/cases.json と benchmarks/coding/cases.json は削除せず、従来の回帰テストとして残します。

v1.1 は v1.0 の text-buffer で、コンストラクタ TextBuffer(initial_text='') の仕様が問題文に抜けていた不整合を修正した版です。問題数と難易度構成は変えていません。

v1.0 と v1.1 の両方の結果を benchmarks/results/archive/ に保持します。

2026-12-07 の予備評価を経て確定しました。v1.1 の予備評価は、LM Studio、YASAKANI、未改修 feat.hari の
off / high で text-buffer を再測定し、ほかの49問は v1.0 の測定結果を引き継いでいます。
正答率は 0.82〜0.90 で、全構成が不正解だった問題はありませんでした。
結果は [@docs/report/20261207-quality-baseline-v1.1.html](../../docs/report/20261207-quality-baseline-v1.1.html) に記録しています。
以後の設定調整は dev セットだけを使います。

## 採点

| kind | 採点方法 |
|---|---|
| numeric | ANSWER: <number> を抽出し、許容誤差内か比較 |
| choice | ANSWER: <option> を正規化して完全一致 |
| code | bwrap 内で参照テストを実行 |
| text | 必須トークンの存在を確認 |

LLM による主観採点は使いません。数値・数式・コード実行・自動テストだけで判定します。
各問題の正解は verify_cases.py が独立実装で再計算し、コード問題は参照解を実行して検証します。

## 実行

    # 最終50問（機能採用の判断）
    local-llm benchmark --suite quality --backend lmstudio --effort high

    # 固定の10問スモーク（回帰確認。調整には使わない）
    local-llm benchmark --suite quality --quick --backend lmstudio --effort high

    # 調整用12問（設定探索）
    local-llm benchmark --suite quality-dev --backend lmstudio --effort high

結果 JSON は benchmarks/results/ に保存されます。meta に backend、model、effort、
サンプリング設定が入り、各結果に domain、difficulty、split、timeout、loop、
reasoning_tokens、output_tokens が入ります。

## HTML 報告

複数の結果 JSON から、構成別・難易度別・分野別の表を持つ spec を生成します。

    python3 scripts/quality_report.py /tmp/opencode/quality-spec.json \
      benchmarks/results/quality-run/bench-*.json --date 2026-12-07 --slug quality-comparison
    python3 scripts/generate_benchmark_report.py /tmp/opencode/quality-spec.json
    python3 scripts/generate_benchmark_report.py --index

同じバージョンと SHA-256 の最終セットについて、構成ごとに50問すべてを1回実行した結果を指定します。
Quick 実行や複数回の試行を含むファイルは受け付けません。
生成されるHTMLには、50問の正誤ヒートマップ、ケース別の推論時間と思考トークン、
構成間の共通誤答数・Jaccard係数、off/highの相補性が入ります。

## 検証

    python3 benchmarks/quality/build_cases.py      # 正解を再計算して JSON を再生成
    PYTHONPATH=src python3 benchmarks/quality/verify_cases.py
    PYTHONPATH=src python3 -m pytest -q tests/test_benchmark.py

## 設計上の制約

- 1問は独立した短時間タスクとし、外部ツールやリポジトリ全体の調査を要求しない。
- 難易度は専門知識ではなく、推論段数・問題規模・制約数で調整する。
- 正解が一意に決まる問題だけを採用する。
- 公開ベンチマークからの転載はしていない。学習データへの混入は否定できないため、
  正答率の絶対値ではなく構成間の相対比較を主目的とする。
- 全構成で飽和しないこと、および全構成で全滅しないことを予備評価で確認する。
