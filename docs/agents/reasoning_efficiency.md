# 推論ループ検出と reasoning-efficiency ベンチマーク

## 目的と現状

Qwen4-35B-A3B の長時間推論に現れる反復・停滞・終了遅延を、最終回答の正誤とは別に測る。
検出器、ラベル付き回帰データ、LM Studio / YASAKANI 共通のベンチマーク入口、反ループ指示と日本語出力指示の適用機構を実装した。

現時点で次は未検証である。

- 実ログ（セクション2の症状）の原文取得とラベル付け
- YASAKANI 実行時のライブ検証
- Agent ツール実行を含む sandbox 評価
- オンライン検出と自動復旧
- 本評価の試行数（5回以上）と統計処理

合成データによる検出器評価は Precision 1.0、Recall 1.0、F1 1.0、正常ログの偽陽性率 0.0 だった。
ただし 17 個の小規模な合成ラベルに対する値であり、未知の実ログへの一般化を意味しない。
閾値は実ログで校正する前提であり、この数値を性能保証として扱わない。

## 構成

| パス | 役割 |
|---|---|
|  src/local_llm/reasoning/text.py  | トークン化、文・段落分割、アンカー抽出、類似度の基礎 |
|  src/local_llm/reasoning/lexical.py  | n-gram 反復率、重複区間、最長反復、連続反復 |
|  src/local_llm/reasoning/semantic.py  | 文・段落の完全一致と TF-IDF/Jaccard による言い換え検出 |
|  src/local_llm/reasoning/progress.py  | 進展シグナル、停滞区間、反復クレーム |
|  src/local_llm/reasoning/tool_loop.py  | ツール呼び出しの正規化と同一結果反復の検出 |
|  src/local_llm/reasoning/detector.py  | 検出器の統合、分類、レポート生成 |
|  src/local_llm/reasoning/evaluation.py  | ラベル付きデータに対する Precision / Recall / F1 |
|  src/local_llm/reasoning/live.py  | 実モデルの reasoning-efficiency 実行と集計 |
|  benchmarks/reasoning_efficiency/  | ケース、合成ログ、注釈、結果 |
|  configs/reasoning-benchmark.toml  | 検出閾値と安全上限 |
|  configs/prompts/  | 反ループ指示と日本語出力指示の正本 |
|  configs/reasoning-policy.json  | 許可リストと指示の有効化状態 |
|  integrations/opencode/qwen4-policy.js  | OpenCode V2 の context フック |
|  scripts/analyze_reasoning_trace.py  | 保存済みトレースの単体解析 |
|  scripts/verify_reasoning_policy.py  | プラグインの適用ログ確認 |

## トレース形式

単一ターンは次の形で保存する。複数ターンは  turns  配列を使う。

```json
{
  "trace_id": "l01",
  "backend": "lmstudio",
  "model": "qwen4-35b-a3b",
  "effort": "high",
  "turns": [
    {
      "reasoning": "...",
      "answer": "...",
      "tool_calls": [
        {"name": "read_file", "arguments": {"path": "a.toml"},
         "result": "...", "after_text": "Let me read the file."}
      ],
      "finish_reason": "stop",
      "elapsed_seconds": 12.3,
      "compaction": false
    }
  ]
}
```

  tool_calls  は  after_text  （その文字列の直後に呼び出しがあったとみなす）または  at_token  （ターン先頭からの語トークン数）で位置を与える。
  compaction  が true のターンはコンパクション後として扱う。

### トークン単位

反復率と検出位置は語トークンで数える。Tokenizer は  tokenizer: "word"  と記録する。
モデルの実トークン数は API の usage がある場合だけ  reasoning_tokens  に入れ、推定値と混ぜない。
冗長トークン数は検出区間の語トークン和であり、実測値ではない。

## 検出

- Lexical: 3/5/8/16-gram の反復率、直近 256/512/1024/2048 語の窓、16-gram の重複区間、連続同語、最長反復部分列。
- Sentence / Paragraph: 正規化した完全一致と、TF-IDF コサインまたは Jaccard。閾値は 0.85（強一致）と 0.70（共有アンカーがある言い換え）。
- Semantic: 上記の言い換えのうち、新しい数値・サイズ・パス・識別子・引用・代入を含まないもの。単位換算は 5% の相対差まで同一とみなす。
- Calculation: 入力・演算・結果を正規化して同一計算を検出する。  Check  /  verify  /  test  /  substitute  を含む独立検算は除外する。
- Hypothesis / Intent / Planning: 仮説・要求解釈・実行計画の再出現を、類似度とツール呼び出しの有無で判定する。
- Tool: 同一の名前・正規化引数・同一結果が、状態変更を挟まずに再出現した場合だけ反復とする。
- Termination: 結論表明の後、新しいアンカーを伴わない推論が 30 語以上続く場合。
- Cross-turn / Context: 反復区間が前ターンにある場合に cross_turn、間に compaction があれば context も付ける。

複数分類の同時付与を許す。  loop_detected  は信頼度 0.5 以上かつ最小長を満たす検出がある場合に true とする。
  loop_score  は冗長率・意味反復率・窓反復率・検出数の合成であり、単独の判定には使わない。

### 検出器の評価

    local-llm benchmark --suite reasoning-detector
    local-llm benchmark --suite reasoning-detector --trace path/to/trace.json

 fixtures  と  annotations  の組み合わせで、注釈区間と検出区間の重なり、検出遅延、IoU を測る。
現在の合成データは 10 種類の異常と 6 種類の正常長時間推論を含む。ラベルの一部は症状記述から再構成したものであり、原文ではない。
  benchmarks/reasoning_efficiency/fixtures/observed_loops/  の  README  に出典を記す。

### Agentベンチマーク

  --suite reasoning-agent  は、隔離したsandboxでファイル変更とテスト実行を行います。

    local-llm benchmark --suite reasoning-agent --backend yasakani --effort off

2026-12-06の実測では、YASAKANI off が 11.5秒で
  configs/model.toml  の比率を 0.38/0.62 から 0.40/0.60 に変更し、 pytest -q  を 1 passed で完了しました。
推論トレースはOpenCodeのセッションDBから取得し、ループ検出器に渡します。
LM Studio経由は、Phase 1後半のCUDA0割当不足のため未実施です。

### 実ログ

OpenCode のセッションDBから、次の3セッションを評価用に書き出しました。

- VRAM配分を5060 Ti側に寄せる（20ターン、26,324語トークン）
- リポジトリ内の宣伝動画の作り方（26ターン、7,141語トークン）
- 宣伝動画セッション内の promotion_movie 調査と人気モデル調査

書き出しは  scripts/export_opencode_trace.py  で行い、ホームパスと認証情報を匿名化し、ツール結果はSHA-256に置き換えています。
原文は変更していません。

実ログには 21 区間の注釈を付けました。ラベルは「重度の反復」「軽度の再解釈」「有効な再計算」を区別していますが、全候補を網羅した完全ラベルではありません。
そのため実ログは  partial: true  として recall のみを評価し、注釈外の検出は precision の分母に入れません。

| 指標 | 合成データ | 実ログ |
|---|---:|---:|
| 注釈区間 | 15 | 21 |
| Recall | 1.0 | 0.857（18/21） |
| Precision | 1.0 | 未確定（部分ラベル） |
| 検出遅延の中央値 | 0 | 12 語トークン |
| 区間IoUの中央値 | 0.972 | 0.256 |
| 注釈外の候補 | 0 | 291 |

実ログの再現率は合成データより低く、注釈外の候補は多いです。これは閾値が合成データに適合していることを示します。
実ログを見て閾値を調整した結果を、独立した評価として報告してはいけません。次の調整は、別の未使用ログで行う必要があります。

### 検出できなかった3区間

1. VRAMセッションの代数再計算（C0, N0, M0 を使う式）。
   計算検出器は数値の二項演算だけを正規化するため、記号式の再計算を拾えません。
2. VRAMセッションの計画再開。
   「LM Studioの設定を確認する」という計画の類似度が閾値0.70を下回りました。
3. 人気モデル調査の単位推測。
   9e9 などの新しい数値アンカーを含むため、進展ありと判定されました。

これらは閾値を実ログに合わせて下げるのではなく、記号計算の正規化、計画の対象語彙、
数値の新規性と主張の新規性を分ける設計で対処するべきです。

## reasoning-efficiency

    local-llm benchmark --suite reasoning-efficiency --backend lmstudio --effort high
    local-llm benchmark --suite reasoning-efficiency --backend yasakani --effort high
    local-llm benchmark --suite reasoning-efficiency --backend all
    local-llm benchmark --suite reasoning-efficiency --backend all --quick
    local-llm benchmark --suite reasoning-efficiency --backend all --sweep sampling
    local-llm benchmark --suite reasoning-efficiency --backend all --sweep instructions

バックエンド定義は  configs/local-llm.toml  を正本とする。GPU Resource Manager のリースを経由し、両バックエンドを同時にロードしない。
  --quick  はケース数と試行数を絞る。  --limit  はケース数、  --max-tokens  は出力上限である。

### 指標

- 正答率、タスク成功率、最終回答の有無、  finish_reason == "length"  の件数
- 思考トークン数、回答トークン数、reasoning_overhead（思考 / max(回答, 1)）、総処理時間、P95
- ループ発生率、推定冗長トークン比率
- 多言語混入率: コードブロックを除いた英字の、日本語文字＋英字に対する比率
- 日本語の自然さ: 仮名比率、日本語文字比率、平均文長から作る代理指標

日本語の自然さは人間評価の代替ではない。字面の指標であり、内容の正確さや読みやすさを保証しない。

### 指示の4条件

  --sweep instructions  は次の4条件を同一ケースで比較する。

1. 指示なし
2. 反ループ指示のみ
3. 日本語出力指示のみ
4. 両方

追加プロンプトの文字数と語数も保存する。各試行の思考・回答・レポートは  traces/  に保存する。

## 指示の適用

正本は  configs/prompts/anti-loop.md  と  configs/prompts/japanese-output.md  である。両者は独立して有効化できる。
  configs/reasoning-policy.json  の  allowlist  はプロバイダーIDとモデルIDの組で指定する。現在は  lmstudio  と  yasakani  の  qwen4-35b-a3b  のみを許可する。

OpenCode V2 では  ctx.session.hook("context")  の  event.system  に追記する。既存のシステムプロンプトは置換しない。
  <!-- local-llm:reasoning-policy -->  マーカーで重複を防ぐ。フックはリクエストごとに評価するため、モデルを切り替えたリクエストには適用されない。

プラグインは  ~/.config/opencode/plugins/qwen4-policy.js  からリポジトリ実体へ symlink している。既定は  enabled: false  であり、通常運用では何も追加しない。
グローバル AGENTS.md は変更しない。

    ln -sf "$PWD/integrations/opencode/qwen4-policy.js" ~/.config/opencode/plugins/qwen4-policy.js

    LOCAL_LLM_POLICY_ENABLED=1 \
    LOCAL_LLM_POLICY_INSTRUCTIONS=anti_loop,japanese_output \
    LOCAL_LLM_POLICY_DEBUG=1 \
    opencode run --standalone --model lmstudio/qwen4-35b-a3b#off "..."
    scripts/verify_reasoning_policy.py --expect applied

環境変数は検証用の上書きであり、恒常設定は JSON 側で行う。

### 確認済みの範囲

- LM Studio の実リクエストで、  lmstudio / qwen4-35b-a3b  に 2 指示が追加された（  applied: true  ）。
- ローカルの模擬 OpenAI 互換プロバイダーへの実リクエストで、システムプロンプトにマーカーが含まれないことを確認した。
- 外部プロバイダー、別モデル、無効時、マーカー既存時は追加しないことをプラグイン単体テストで確認した。
- 同一システム内で 2 回フックが走っても重複しない。
- YASAKANI は同じ許可リストに入れているが、ライブのモデルリクエストでは未確認である。

## 実測レポート

  benchmarks/results/reasoning/20261206/report.html  に、Phase 1–4のグラフ付きHTML報告を保存しています。
レポートの入口は  docs/report/index.html  です。総合報告は  docs/report/20261206-local-llm-report.html  で、
Prefill/Decode、Agent、サンプリング、モデル選択の実測結論をまとめています。Phase別サンプリングの可否は
[@docs/agents/phase_sampling.md](phase_sampling.md) に記録しています。

2026-12-06 の追加評価では、temperature 0.85 は5ケース×5試行で既定を上回らず、
日本語指示は日本語比率とループ率を改善しました。Agent では YASAKANI low が high より
高速で、xhigh はタイムアウトとループが出ました。既定値は変更していません。

## 安全制御

- Python 側のベンチマークは GPU Resource Manager のリース内で実行する。
- 出力上限はケースごとの  max_tokens  と  --max-tokens  で制限する。
- 生の思考ログは機密情報を含み得る。共有前に匿名化し、無条件に Git へ追加しない。
- 失敗・タイムアウト・プリエンプションは除外せず、結果に残す。
- 既定では自動停止・自動復旧を行わない。オンライン検出は未実装である。

## 未対応

- 実ログの原文とラベル
- 設定変更 sandbox リポジトリと Agent ツール実行
- オンライン検出（Phase A/B/C）
- 本評価の反復数と信頼区間
- YASAKANI のライブ比較
- 量子化・KV Cache・投機的デコードの比較

優先順位と作業単位は  docs/issues/1206_reasoning_benchmark_pending.md  に記す。
