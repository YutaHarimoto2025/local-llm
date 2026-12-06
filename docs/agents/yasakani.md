# YASAKANI: 第二のローカル推論バックエンド

YASAKANI v0.6.6 を、LM Studio 版 Qwen4-35B-A3B と併存させる形で導入した記録です。
現行の正本はこの文書で、数値は実測後に追記しています。未測定は「未測定」と明記します。

## 結論

YASAKANI は **5060 Ti 単体・単一リクエスト専用**のバックエンドです。
Qwen4 のエンジンには 2GPU 分散と並列推論の実装がないため、LM Studio の
「2GPU・384K 共有・4並列」と同等の構成は原理的に作れません。

| 項目 | LM Studio | YASAKANI |
|---|---|---|
| GPU | 4080 + 5060 Ti（層分割 0.38/0.62） | 5060 Ti 単体（`--device 1`） |
| 量子化 | Q4_K_M（約 4.8 bpw） | Speed-Light 12GB v2（約 2.2 bpw） |
| コンテキスト | 393,216 共有 | 524,288（単一リクエスト） |
| 並列 | 4 | 1 |
| 思考エフォート | off / high（low・xhigh は on へフォールバック） | off / low / high / xhigh（4段階が別実装） |
| KV | Q4_0（Unified） | RotG4 + FP8 Indexer |
| 投機的デコード | なし（MTP 無効） | DFlash2 + Hybrid Lookup |
| PLE（38 GiB の N-gram 表） | GPU/CPU 常駐 | ホスト RAM へ退避（GPU 0 GiB） |

量子化が違うため、品質の差はエンジン差と量子化差に分離できません。
比較できるのは速度・VRAM・長コンテキスト耐性・機能の有無です。

## 根拠（ソースで確認した制約）

- 2GPU 分散なし:  `include/yskn_qwen4_abi.h`  の `yskn_q4_create_params` は
  `int32_t device` を1つだけ持つ。TP の `yskn_open_tp()` は  `include/yskn_abi.h` 
  （Qwen3.8-27B / Inkling-2 系）にのみ存在する。
- 並列なし: 同ヘッダに `Single-request serialized` と明記。multi-stream の
  `yskn_ms_load/commit/unload` は `yskn_*` ABI 側だけで、`yskn_q4_*` にはない。
- 32GB tier は 16GB カードに載らない（重み 17.92 GiB）。
- off/low/high/xhigh は  `python/yasakani/qwen4_tokenizer.py`  の
  `QWEN4_EFFORT_ALIASES` で別値に解決される。LM Studio のようなフォールバックはない。
- 公式配布バイナリは Windows DLL のみ。Linux は  `libyskn_qwen4.so`  をソースからビルドする。

## ビルド環境

システムの CUDA 12.4 は変更せず、ユーザー領域に CUDA 13.2 を展開しています
（sm_120 = RTX 50 系は CUDA 13 が必要）。

| 項目 | 値 |
|---|---|
| CUDA Toolkit | 13.2.78（ ~/opt/cuda-13.2/usr/local/cuda-13.2 ） |
| ビルド arch | `89-real;120a` |
| ソース |  ~/opt/yasakani-0.6.6 （v0.6.6、コミット e900f938f14ed6f05bd0f1eaee261067ce31b26a） |
| ライブラリ |  ~/opt/yasakani-0.6.6/build/bin/libyskn_qwen4.so  （28 MB） |
| Python |  ~/opt/yasakani-0.6.6/.venv  （yasakani 0.6.6） |
| モデル |  ~/models/qwen4-yasakani  （Speed-Light 12GB v2 + PLE4 + DFlash2 Q8 + Vision Q8） |

再現手順は  scripts/setup_yasakani.sh  にまとめています。sudo は不要です。

## モデル選択の根拠

現在の空き VRAM でプランナ（ `python/yasakani/qwen4_gpu_plan.py` ）を実行した結果です。

| GPU | プロファイル | DFlash2 | 最大 ctx | 推定 VRAM |
|---|---|---|---:|---:|
| 5060 Ti | Speed-Light 12GB | 有 | 524,288 | 15.45 GiB |
| 5060 Ti | Quality 16GB | 無 | 32,768 | 15.83 GiB |
| 4080 | Speed-Light 12GB | 有 | 24,576 | 12.77 GiB |
| 4080 | Speed-Light 12GB | 無 | 131,072 | 12.60 GiB |

4080 はデスクトップが 3 GB 前後を消費するため、DFlash2 を有効にすると 24K まで落ちます。
16GB カードで 512K を取れるのは 5060 Ti + Speed-Light 12GB の組み合わせだけです。

## GPU Resource Manager との統合

両バックエンドは排他グループ `qwen4` に入ります。優先度は同等（20）です。

- **同時に常駐するのは 1 つだけ。** 同じグループの別ジョブが VRAM を要求すると、
  常駐側は idle のときだけ退去します（`releasable` フラグ）。
- **計算中は退去しません。** リースが動いている間は後続の load 要求が待機します。
- GPU 計算（priority 100）は従来どおり両方を退去させます。
- YASAKANI は 3600 秒 idle でアンロードします（TTL）。LM Studio は自前の TTL に任せます。
- YASAKANI のライフサイクルは systemd ユーザーユニット
  `yasakani-serve.service` で、gpu-rm が必要時に start / stop します。

設定は  configs/gpu-rm.toml  の `[jobs.qwen4-yasakani]` です。VRAM 予約値は
実測後に確定します（それまでは暫定値）。

## CLI・API

```bash
local-llm ask --backend yasakani "質問"
local-llm ask --backend lmstudio "質問"
local-llm batch tasks.json --backend yasakani
local-llm benchmark --backend all --quick
local-llm serve --backend yasakani     # 外部エージェント用の受付プロキシ (8766)
local-llm serve --backend lmstudio     # 同 (1240)
```

Python:

```python
from local_llm import LocalLLMClient
client = LocalLLMClient(backend="yasakani")
print(client.ask("...").text)
```

外部エージェント（OpenCode 等）はバックエンドのポートではなく受付プロキシへ接続します。
プロキシがリクエストごとに GPU リースを取得するため、常駐の入れ替えと GPU 計算の
優先が保証されます。`local-llm serve` を経由しない直接接続は、この保証を迂回します。

## 確認状況

| 項目 | 状態 |
|---|---|
| ビルド | 完了 |
| モデル取得 | 完了 |
| ロード・512K | 未測定 |
| Vision / Tool Calling | 未測定 |
| off / low / high / xhigh | 未測定（off と high のみ client で公開） |
| 速度・VRAM | 未測定 |
| LM Studio との切替 | 未測定 |
