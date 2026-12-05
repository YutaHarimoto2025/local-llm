# Qwen4-35B-A3B 運用仕様

2026-12-05 時点の実環境を確認して記載しています。

## ハードウェア・ソフトウェア

| 項目 | 値 |
|---|---|
| OS | Ubuntu 24.04 |
| GPU 0 | RTX 4080 16,376 MiB |
| GPU 1 | RTX 5060 Ti 16,311 MiB |
| Driver / CUDA | 595.99.02 / 13.2 |
| LM Studio | 0.4.30 Build 2 |
| 推論ランタイム | llama.cpp 2.86.0（cuda12-avx2） |
| AppImage | ~/Applications/LM-Studio-0.4.30-2-x64.AppImage |
| 旧 AppImage | ~/Applications/LM-Studio-0.4.21-2-x64.AppImage（ロールバック用） |

## モデル

- 配布: lmstudio-community/Qwen4-35B-A3B-GGUF
- 量子化: Q4_K_M（36,078,191,840 bytes）
- アーキテクチャ: qwen4exp
- 常駐重み: 約 20.48 GiB、N-gram 埋め込み 14.08 GB は遅延読み込み
- Vision: mmproj-Qwen4-35B-A3B-BF16.gguf
- モデルキー: `qwen4-35b-a3b`

## ロード設定

LM Studio のモデル別設定（`~/.lmstudio/.internal/user-concrete-model-default-config/`）で
以下を固定しています。

| 項目 | 値 | 設定キー |
|---|---|---|
| コンテキスト | 393216 | llm.load.contextLength |
| 並列 | 4 | llm.load.numParallelSessions |
| Unified KV | true | llm.load.useUnifiedKvCache |
| K/V Cache | q4_0 / q4_0 | llm.load.llama.k/vCacheQuantizationType |
| Flash Attention | true | llm.load.llama.flashAttention |
| GPU 分散 | 0.38 / 0.62（4080 / 5060 Ti） | load.gpuSplitConfig (custom) |
| Batch / Microbatch | 1024 / 256 | llm.load.llama.eval/physicalBatchSize |
| Offload | 1.0（全層） | llm.load.llama.acceleration.offloadRatio |

実測 VRAM はモデル分で 4080 約 11.4 GiB、5060 Ti 約 15.1 GiB。5060 Ti はほぼ上限まで使い、4080 は残りを担当します。比率を 0.65 以上にすると KV キャッシュの確保に失敗するため、0.62 が実用上の上限です。

## 思考エフォート

- 有効: `off`（reasoning_effort=none）、`high`（LM Studio の reasoning on）
- 無効: `low` / `xhigh`（LM Studio が on にフォールバックし、警告を出す）
- 既定: high

サンプリングは Qwen 公式推奨値を使用します。

| モード | temperature | top_p | top_k | presence |
|---|---|---|---|---|
| high | 1.0 | 0.95 | 20 | 0.0 |
| off | 0.7 | 0.80 | 20 | 1.5 |

## API

- OpenAI 互換: `http://127.0.0.1:1234/v1`
- 画像入力、Tool Calling、ストリーミング、`reasoning_content` に対応
- 構造化出力は `response_format` の `json_schema` に対応。`json_object` は 400 になる
- `chat_template_kwargs` は LM Studio が無視するため使用しない
- JIT ロード: 未ロード状態のリクエストで自動ロード（数秒）
- Idle TTL: 3600 秒（1 時間）

## GPU Resource Manager

- 実装: `src/local_llm/gpu_rm/`（サービス `gpu-rm` が使用）
- 設定: `configs/gpu-rm.toml`
- Qwen4: priority=20、preemptible=true、shared=true、予約 12000 / 15600 MiB
- GPU 計算: priority=100、preemptible=false
- 直接 API は共有リースを取得し、GPU 計算中は待機・タイムアウトする

## 実測性能（2026-12-05、更新後）

| 並列 | off 実効 | high 実効 |
|---|---|---|
| 1 | 83.9 tok/s | 83.0 tok/s |
| 2 | 127.7 tok/s | 127.8 tok/s |
| 3 | 168.9 tok/s | 153.4 tok/s |
| 4 | 177.3 tok/s | 175.1 tok/s |

| 入力 | Prefill |
|---|---|
| 16K | 約 3,880 tok/s |
| 64K | 約 4,830 tok/s |
| 128K | 約 6,540 tok/s |
| 256K | 約 5,350 tok/s |

4 並列時のピーク VRAM は 4080 14,253 MiB（うちモデル分 11,716）、5060 Ti 15,457 MiB（うちモデル分 15,436、空き 854 MiB）。
同一時刻のモデル分合計は 27,152 MiB（4080 11,716 + 5060 Ti 15,436、2026-12-06 測定、比率 0.38/0.62）。
GPU ごとのピークと合計ピークは別項目として記録します。

## MTP（調査結果）

- GGUF には MTP 層（blk.40.nextn.*）が含まれ、LM Studio 0.4.30 は draft-mtp に対応しています。
- 32K・1並列では MTP 有効 99.8 tok/s、無効 87.5 tok/s（約 +14%）。
- 384K では MTP 用 KV を確保できず、ロードが失敗します（failed to allocate buffer for kv cache）。
- 現行構成では無効のままです。有効化にはコンテキスト短縮か VRAM 増が必要です。

## 並列・VRAM 測定の補足

- 4並列（短入力）のピークは 4080 15,477 MiB、5060 Ti 15,627 MiB（空き 899 / 684 MiB）。
- 4並列で各 88K 入力（合計 352K）の測定は、空き VRAM が 1.5 GB 未満のため安全側で中止しました。
- 単一入力では 16K / 64K / 128K / 256K まで測定済みです。

## 検証スクリプト

- `scripts/verify_environment.py`: autostart、API、GPU RM、JIT、TTL 3600 秒、GPU 計算による退避を確認。再起動は行いません。
- `scripts/verify_mixed_parallel.py`: OpenCode 2 件と直接 CLI 2 件を同時実行し、エンジンの parallel=4 と共有リースを確認。
- ベンチマークの生成コードは bubblewrap（ro-bind の /usr、unshare-net、unshare-pid）で実行。

## 復旧手順

```bash
lms ps
lms unload --all
gpu-rm status
systemctl --user restart gpu-rm     # 必要な場合のみ
local-llm status
```

LM Studio を旧版へ戻す場合は、旧 AppImage を起動し、autostart の Exec を
0.4.21-2 に戻します。設定のバックアップは `~/backups/lmstudio-0.4.21-20261205/`。
