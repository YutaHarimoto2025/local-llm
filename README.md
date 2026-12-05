# local-llm

Qwen4-35B-A3B を LM Studio 上で共有し、OpenCode 以外の Agent からも直接利用するための
クライアント、ベンチマーク、GPU 資源管理のリポジトリです。

## 現在の構成

| 項目 | 値 |
|---|---|
| モデル | Qwen4-35B-A3B（Q4_K_M、GGUF 直利用） |
| LM Studio | 0.4.30 Build 2 |
| 推論ランタイム | llama.cpp 2.86.0（CUDA12） |
| GPU | RTX 4080 16GB + RTX 5060 Ti 16GB |
| コンテキスト | 393,216 |
| 並列 | 4（unified KV を共有） |
| KV Cache | Q4_0 / Q4_0 |
| GPU 分散 | 0.38 / 0.62（4080 / 5060 Ti） |
| Batch / Microbatch | 1024 / 256 |
| Flash Attention | 有効 |
| Vision | 有効（BF16 mmproj） |
| JIT / TTL | 有効 / 3600 秒（1 時間） |
| 思考 | off / high のみ（high が既定） |
| 出力上限 | 8192 |

512K コンテキストは 2×16GB では計算バッファを確保できず、384K で運用しています。
LM Studio は low/xhigh を `on` にフォールバックするため、機能しない選択肢は提供しません。

## クイックスタート

```bash
local-llm status
local-llm ask "この関数の計算量を説明して"
local-llm ask --effort off "このJSONを整形して"
local-llm ask --effort high --file src/main.py "問題点を列挙して"
local-llm ask --image screenshot.png "画面内のエラーメッセージを抽出して"
local-llm batch tasks.json --parallel 4
local-llm benchmark --quick
```

標準入力からも受け付けます。

```bash
cat notes.txt | local-llm ask --effort off "3行で要約して"
```

機械処理用に `--json` を指定すると、回答と統計を分離して出力します。

## Python API

```python
from local_llm import LocalLLMClient

client = LocalLLMClient()
result = client.ask("Explain this Python function.", effort="high")
print(result.text, result.tokens_per_second)

results = client.ask_many(
    ["Summarize document A.", "Extract data from B.", "Draft tests for C.", "Classify D."],
    max_parallel=4,
    effort="off",
)
```

構造化出力は `response_format={"type": "json_schema", ...}` を渡します（`json_object` は 400）。

`ask_many` はタスクごとに成功・例外を返し、1 件の失敗で他を失いません。
`ResourceUnavailable` / `ResourceBusy` / `Preempted` / `BackendError` を区別できます。

## アーキテクチャ

```text
src/local_llm/
  client.py     OpenAI 互換 API クライアント（ストリーミング、画像、統計）
  gpu.py        GPU Resource Manager への共有リース
  cli.py        local-llm コマンド
  benchmark.py  品質・並列・VRAM 測定
  gpu_rm/       GPU Resource Manager 本体（デーモンと CLI）
```

直接 API は毎リクエスト GPU Manager の共有リースを取得します。GPU 計算ジョブが
実行中の場合は待機し、タイムアウト時は `ResourceBusy` を返します。これにより
Qwen4 の再ロードが GPU 計算と重なることを防ぎます。

## GPU Resource Manager

```bash
gpu-rm status
gpu-rm run --job gpu-compute --vram 12000 -- <command>
```

ジョブ定義はリポジトリ内の `configs/gpu-rm.toml`。Qwen4 は共有ジョブとして
登録され、複数の直接 API 呼び出しが 1 つの予約を共有します。

## ベンチマーク

```bash
local-llm benchmark --quick                 # 約 25–60 秒
local-llm benchmark --suite coding
local-llm benchmark --suite vision
local-llm benchmark --suite math
local-llm benchmark --suite effort
local-llm benchmark --suite parallel --detailed
```

結果は `benchmarks/results/` に JSON と Markdown で保存され、比較用に Git 管理します。
GPU ごとのピーク VRAM と、同一時刻の合計ピークは別項目で記録されます。
16K–256K の Prefill 速度も記録されます。生成コードは bubblewrap で
ファイルシステム・ネットワーク・PID を隔離した一時環境で実行します。

## 環境検証

    scripts/verify_environment.py       # 起動・API・RM・JIT・TTL・退避（再起動しない）
    scripts/verify_mixed_parallel.py    # OpenCode 2 + CLI 2 の同時実行

## 設定の正本

- `configs/gpu-rm.toml`: GPU Resource Manager のジョブ定義
- `configs/local-llm.toml`: 直接 API の既定値
- `configs/lmstudio/`: LM Studio 設定のスナップショット（ライブ設定はアプリ管理）
- `configs/systemd/gpu-rm.service`: gpu-rm の systemd ユニット（`~/.config/systemd/user/gpu-rm.service` から symlink）
- `benchmarks/results/`: 測定記録

## 既知の制約

- LM Studio の Qwen4 は reasoning を on/off でしか扱わず、low/xhigh は機能しません。
  段階指定が必要な場合は llama-server 直接起動（`chat_template_kwargs`）が必要です。
- 512K コンテキストは VRAM 不足で不可。
- MTP は 32K では約 14% 高速化しますが、384K では KV を確保できず使用できません。
- GPU 計算（priority 100、非中断）が優先されます。実行中はローカル LLM を
  利用できない場合があります。
- 生成コードのベンチマークは一時ディレクトリとタイムアウトで実行しますが、
  完全なサンドボックスではありません。

## ドキュメント

- `01_user_instruction.md` 起動手順と `lms` / `local-llm` の使い方
- `02_local_llm_setup.md` Qwen3.8 時点の旧構築記録
- `03_qwen3.8-27b_free_endpoint.md` リモート API の記録
- `04_qwen4-35b-a3b.md` 現行構成の詳細仕様
