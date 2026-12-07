# ベンチマークと環境検証

## 品質・性能ベンチマーク

    local-llm benchmark --quick                 # 約 25–60 秒
    local-llm benchmark --suite coding
    local-llm benchmark --suite vision
    local-llm benchmark --suite math
    local-llm benchmark --suite effort
    local-llm benchmark --suite parallel --detailed

結果は  benchmarks/results/  に JSON と Markdown で保存され、比較用に Git 管理します。
GPU ごとのピーク VRAM と、同一時刻の合計ピークを別項目で記録します。
16K–256K の Prefill 速度も記録します。

生成コードのベンチマークは bubblewrap（bwrap 0.9.0）で実行します。 /usr  を読み取り専用で
bind し、 --unshare-all  でネットワーク・PID・IPC 等を分離し、一時 directory だけを書き込み可能に
します。実行は  /usr/bin/python3 -I  です。結果には  sandbox=bwrap  を記録します。

## 3バックエンドの性能比較

    PYTHONPATH=src python3 scripts/benchmark_decode_common.py --mode prose --out benchmarks/results/prose.json
    PYTHONPATH=src python3 scripts/benchmark_decode_common.py --mode cache --out benchmarks/results/cache.json
    PYTHONPATH=src python3 scripts/benchmark_decode_common.py --mode prose --parallel 4 --lengths 4k --out benchmarks/results/parallel-4.json
    python3 scripts/backend_baseline_report.py /tmp/opencode/baseline-spec.json --date 2026-12-07 --slug three-backend-baseline benchmarks/results/prose.json benchmarks/results/cache.json
    python3 scripts/generate_benchmark_report.py /tmp/opencode/baseline-spec.json

3バックエンドに同じ入力を送り、API が返す実トークン数を記録します。
各条件は既定で3試行です。入力長の `max` は API が返す上限から出力枠と余裕を引いた値で、
通常の共通入力とは区別します。YASAKANI の Qwen4 への複数同時送信は直列キュー処理です。

TTFT は思考・回答・ツール呼び出しのいずれかが最初に届くまでの時間です。
最初の回答本文が届くまでの時間も別に保存します。Prefill と Decode の速度には
エンジンが返した計時値を使い、未取得の場合は取得不可と表示します。
Prefix Cache の初回にも、システムプロンプトなど一部が再利用される場合があります。
同じ測定キャンペーンの品質50問は `--quality`、Agent タスク結果は `--agent` で
共通性能の報告に追加できます。

2026-12-07 の [@docs/report/20261207-three-backend-baseline.html](../report/20261207-three-backend-baseline.html)
は、入力長1K〜256K、同時送信1〜4件、出力形式別、長入力の Prefix Cache、上限付近の生成、
品質50問と既存 Agent タスクの結果をまとめています。生データは  benchmarks/results/20261207_phase2a/  です。
LM Studio の JSON 測定は `json_object` が拒否されたため未取得です。
再測定では3バックエンドとも `json_schema` を指定します。

### 改良候補の採用判定

短入力の予備測定では初回 TTFT の相対標準偏差は0.3〜4.5%でした。
候補の詳細比較では、同一条件の中央値で速度と所要時間の実用上の許容差を5%とします。
測定のばらつきで5%の差を判定できない条件は、試行を追加してから採否を判断します。
差を判定できない場合は同等と扱いません。384K・4並列や既存機能の維持は別途確認し、
品質50問で正答から誤答に変わった問題は再測定します。再現する品質低下を伴う候補は
通常運用の既定に採用しません。

## 品質ベンチマーク（50問）

    local-llm benchmark --suite quality --backend lmstudio --effort high
    local-llm benchmark --suite quality --quick --backend lmstudio --effort high
    local-llm benchmark --suite quality-dev --backend lmstudio --effort high

最終評価セットは  benchmarks/quality/cases.json  の50問です。予備評価を終えるまで候補固定として扱い、確定後に変更しません。構成は
数学12、アルゴリズム12、コーディング10、物理8、確率・統計・機械学習5、
計算量理論・暗号3です。難易度は Easy 5、Medium 25、Hard 20 です。
内訳、採点方法、SHA-256、HTML 報告手順は
[@benchmarks/quality/README.md](../../benchmarks/quality/README.md) を参照します。

- 設定調整には  benchmarks/quality/dev/cases.json  の12問を使い、最終50問を調整に使いません。
- --quick は最終セットから固定した10問だけを実行する回帰スモークです。調整には使いません。
- 1問ごとに正誤、推論時間、思考トークン数、回答トークン数、ループ検出、タイムアウトを記録します。
- 品質50問はツールなし・単一ターン・画像なしの条件です。Agent のツール利用評価とは混同しません。
- 数値・数式・コード実行・自動テストで採点し、LLM の主観採点は使いません。
- 既存の math / coding ケースは削除せず、回帰テストとして維持します。

正解の再検証:

    python3 benchmarks/quality/build_cases.py
    PYTHONPATH=src python3 benchmarks/quality/verify_cases.py

2026-12-07 の予備評価（最終セット確定）:

| 構成 | 正答率 | Easy | Medium | Hard | 平均秒 |
|---|---:|---:|---:|---:|---:|
| LM Studio off | 0.90 | 1.00 | 0.88 | 0.90 | 14.5 |
| LM Studio high | 0.86 | 1.00 | 0.88 | 0.80 | 15.8 |
| feat.hari off | 0.86 | 0.80 | 0.80 | 0.95 | 8.7 |
| feat.hari high | 0.88 | 1.00 | 0.88 | 0.85 | 13.7 |
| YASAKANI off | 0.82 | 1.00 | 0.88 | 0.70 | 4.3 |
| YASAKANI high | 0.84 | 1.00 | 0.84 | 0.80 | 7.0 |

全構成で不正解の問題はなく、正答率の飽和もない。レポートは
docs/report/20261207-quality-baseline-v1.1.html。v1.0 との差は text-buffer の仕様修正のみです。以後の設定調整は dev セットだけを使います。

複数の結果 JSON から HTML 報告の spec を作る場合:

    python3 scripts/quality_report.py /tmp/opencode/quality-spec.json \
      benchmarks/results/quality-run/bench-*.json --date 2026-12-07 --slug quality-comparison
    python3 scripts/generate_benchmark_report.py /tmp/opencode/quality-spec.json

標準の品質HTMLには、50問のケース別正誤ヒートマップ、ケース別の推論時間と
思考トークン、構成間の共通誤答数・Jaccard係数、off/highの相補性を含めます。

## 推論ループ

検出器の説明と指標の定義は [@docs/agents/reasoning_efficiency.md](reasoning_efficiency.md) を参照します。

    local-llm benchmark --suite reasoning-detector
    local-llm benchmark --suite reasoning-detector --trace trace.json
    local-llm benchmark --suite reasoning-efficiency --backend lmstudio --effort high
    local-llm benchmark --suite reasoning-efficiency --backend yasakani --effort high
    local-llm benchmark --suite reasoning-efficiency --backend all --quick
    local-llm benchmark --suite reasoning-efficiency --backend all --sweep sampling
    local-llm benchmark --suite reasoning-efficiency --backend all --sweep instructions
    local-llm ask --backend yasakani --effort off "質問"
    local-llm ask --backend lmstudio --effort high "質問"

結果は  benchmarks/results/reasoning/YYYYMMDD/  に保存します。バックエンド定義は
 configs/local-llm.toml  を正本とし、GPU Resource Manager のリースを経由します。
外部エージェントは 1240（LM Studio）または 8766（YASAKANI）の受付プロキシへ接続します。
バックエンドの 1234 / 8790 は管理・診断用です。

合成データによる検出器評価は小規模であり、実ログへの一般化を示しません。
  reasoning-agent  は sandbox の Agent 実行部が未実装のため、現状は明示的にエラーを返します。

## 環境検証

    scripts/verify_environment.py       # autostart・API・GPU RM・JIT・TTL・退避（再起動しない）
    scripts/verify_mixed_parallel.py    # OpenCode 2 件 + CLI 2 件の同時実行
    scripts/verify_reasoning_policy.py  # 指示追加の適用ログを確認

 scripts/verify_environment.py  は次を確認します。

1. LM Studio の autostart entry
2. LM Studio API の応答
3. GPU Resource Manager が 2 GPU を認識していること
4. JIT ロードの成功
5. idle TTL が 3600 秒で、 lms ps  が  / 1h  を表示すること
6. GPU 計算による退避と、計算終了後の復旧

実 PC の再起動をまたぐ確認は未実施です。[@docs/issues/1206_reboot_verification.md](../issues/1206_reboot_verification.md)

## テスト

    PYTHONPATH=src python3 -m pytest -q tests

変更後は  local-llm benchmark --quick  で品質と速度の退行を確認します。
