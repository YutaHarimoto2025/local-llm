# Qwen4-35B-A3B 運用仕様

2026-12-05 時点の実環境を確認して記載しています。現行構成の正本です。

## ハードウェア・ソフトウェア

| 項目 | 値 |
|---|---|
| OS | Ubuntu 24.04 |
| GPU 0 | RTX 4080 16,376 MiB |
| GPU 1 | RTX 5060 Ti 16,311 MiB |
| Driver / CUDA | 595.99.02 / 13.2 |
| LM Studio | 0.4.30 Build 2 |
| 推論ランタイム | llama.cpp 2.86.0（cuda12-avx2） |
| AppImage |  ~/Applications/LM-Studio-0.4.30-2-x64.AppImage  |
| 旧 AppImage |  ~/Applications/LM-Studio-0.4.21-2-x64.AppImage  （ロールバック用） |

## モデル

- 配布: lmstudio-community/Qwen4-35B-A3B-GGUF
- 量子化: Q4_K_M（36,078,191,840 bytes）
- アーキテクチャ: qwen4exp
- 常駐重み: 約 20.48 GiB。N-gram 埋め込み 14.08 GB は遅延読み込み
- Vision: mmproj-Qwen4-35B-A3B-BF16.gguf
- モデルキー:  qwen4-35b-a3b 

## ロード設定

LM Studio のモデル別設定（ ~/.lmstudio/.internal/user-concrete-model-default-config/ ）で
以下を固定しています。スナップショットは  configs/lmstudio/model-defaults-qwen4.json  です。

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

実測 VRAM はモデル分で 4080 約 11.4 GiB、5060 Ti 約 15.1 GiB。5060 Ti をほぼ上限まで使い、
4080 が残りを担当します。比率を 0.65 以上にすると KV キャッシュの確保に失敗するため、
0.62 が実用上の上限です。

デスクトップが GPU0 を使用している状態では、再ロードが
  unable to allocate CUDA0 buffer  で失敗することがあります。ベンチマークでは
 lms load qwen4-35b-a3b -c 262144 --parallel 1 --gpu max  で回避できました。
これは一時設定であり、通常運用の 393216 / 4並列は変更していません。

## ロードプロファイルと CUDA0 失敗の原因

2026-12-07 の調査で、  unable to allocate CUDA0 buffer  は VRAM 容量不足ではなく、
同時 JIT ロードによる二重ロードが原因と判明しました。失敗ログには
 qwen4-35b-a3b  と  qwen4-35b-a3b:2  が同時に loading になり、2 個目が
8,299,330,560 バイト（7,914.86 MiB）の CUDA0 バッファを確保できずに失敗した記録があります。
単一ロードは同じ空き容量で成功します。

現在は  needs_load = true  とし、GPU RM が job 単位で直列に  lms load  を実行します。
VRAM が足りない場合は 384K/4 → 384K/2 → 320K/4 → 288K/4 → 256K/4 の順に落とします。
batch 1024 / ubatch 256、KV q4_0、Flash Attention、Unified KV は維持します。

| プロファイル | 実ctx | 並列 | GPU0 peak | GPU1 peak | Prefill | Decode |
|---|---:|---:|---:|---:|---:|---:|
| 384K/4 | 393,216 | 4 | 15,046 | 15,459 | 3,462 | 74.1 |
| 384K/2 | 393,216 | 2 | 15,253 | 15,565 | 3,510 | 73.6 |
| 320K/4 | 327,680 | 4 | 15,297 | 15,589 | 3,512 | 73.8 |
| 288K/4 | 294,912 | 4 | 15,053 | 15,301 | 3,507 | 73.6 |
| 256K/4 | 262,144 | 4 | 14,843 | 15,015 | 3,541 | 73.4 |

単位は MiB と tok/s。36:64 の測定値です。384K/3 は VRAM が増えるため候補から外しました。
分散比率 36:64 は 38:62 より GPU0 を約 112 MiB 節約しますが、Prefill が約 1.8% 低下します。
恒久変更は未実施です。

## 思考エフォート

- 有効:  off （reasoning_effort=none）、 high （LM Studio の reasoning on）
- 無効:  low / xhigh （LM Studio が on にフォールバックし、警告を出す）
- 既定: high

サンプリングは Qwen 公式推奨値を使用します。

| モード | temperature | top_p | top_k | presence |
|---|---|---|---|---|
| high | 1.0 | 0.95 | 20 | 0.0 |
| off | 0.7 | 0.80 | 20 | 1.5 |

## API

- OpenAI 互換:  http://127.0.0.1:1234/v1 
- 画像入力、Tool Calling、ストリーミング、 reasoning_content  に対応
- 構造化出力は  response_format  の  json_schema  に対応。 json_object  は 400 になる
-  chat_template_kwargs  は LM Studio が無視するため使用しない
- JIT ロード: 未ロード状態のリクエストで自動ロード（数秒）
- Idle TTL: 3600 秒（1 時間）。設定の詳細は  configs/lmstudio/app-settings.json 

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

4 並列時のピーク VRAM は 4080 14,253 MiB（うちモデル分 11,716）、
5060 Ti 15,457 MiB（うちモデル分 15,436、空き 854 MiB）。
同一時刻のモデル分合計は 27,152 MiB（比率 0.38/0.62、2026-12-06 測定）。

## 現行構成の制約

- 512K コンテキストは VRAM 不足で不可。384K で運用する。
- MTP は 384K では KV を確保できず使用しない。経緯は [@docs/open/1206_mtp_384k.md](../open/1206_mtp_384k.md)。
- 4 並列で各 88K 入力（合計 352K）の測定は未実施。空き VRAM 1.5 GB 未満のため安全側で中止した。

## 復旧手順

    lms ps
    lms unload --all
    gpu-rm status
    systemctl --user restart gpu-rm     # 必要な場合のみ
    local-llm status

LM Studio を旧版へ戻す場合は、旧 AppImage を起動し、autostart の Exec を 0.4.21-2 に戻します。
設定のバックアップは  ~/backups/lmstudio-0.4.21-20261205/  にあります。
