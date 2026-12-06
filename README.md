# local-llm

Qwen4-35B-A3B を LM Studio、YASAKANI、feat.hari（llama.cpp）で共有し、
OpenCode 以外の Agent からも直接利用するためのクライアント、ベンチマーク、
GPU 資源管理のリポジトリです。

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
| JIT / TTL | 有効 / 3600 秒（1 時間） |
| 思考 | off / high のみ（high が既定） |

## クイックスタート

```bash
local-llm status
local-llm ask "この関数の計算量を説明して"
local-llm ask --effort off "このJSONを整形して"
local-llm batch tasks.json --parallel 4
local-llm benchmark --quick
local-llm benchmark --suite quality --quick   # 固定10問の品質スモーク
local-llm benchmark --suite quality           # 50問の品質評価
```

Python からは `LocalLLMClient` を使います。CLI、Python API、既定値の詳細は
[@docs/agents/client.md](docs/agents/client.md) を参照してください。

## ドキュメント

- 正本: [@docs/agents/project.md](docs/agents/project.md)
  - モデルと LM Studio: [@docs/agents/qwen4.md](docs/agents/qwen4.md)
  - GPU 資源管理: [@docs/agents/gpu_rm.md](docs/agents/gpu_rm.md)
  - 直接 API と CLI: [@docs/agents/client.md](docs/agents/client.md)
  - ベンチマークと検証: [@docs/agents/benchmark.md](docs/agents/benchmark.md)
- 人間向けの要点: [@docs/humans/index.html](docs/humans/index.html)
- 将来の構想: `docs/open/`
- 直近の課題: `docs/issues/`
- 完了・旧版の記録: `docs/archive/`
- 文書の配置と参照規則: [@docs/agents/docs_management.md](docs/agents/docs_management.md)

## 設定の正本

- `configs/gpu-rm.toml`: GPU Resource Manager のジョブ定義
- `configs/local-llm.toml`: 直接 API の既定値
- `configs/lmstudio/`: LM Studio 設定のスナップショット（ライブ設定はアプリ管理）
- `configs/systemd/gpu-rm.service`: gpu-rm の systemd ユニット
- `benchmarks/results/`: 測定記録

## 既知の制約

- 512K コンテキストは VRAM 不足で不可。384K で運用しています。
- GPU 分散は 0.65 以上にすると KV キャッシュを確保できません。
- MTP は 384K では使用できません。[@docs/open/1206_mtp_384k.md](docs/open/1206_mtp_384k.md)
- GPU 計算（priority 100、非中断）が優先されます。実行中は Qwen4 を利用できない場合があります。
- LM Studio は終了時に設定をメモリ上の値で上書きします。
  [@docs/issues/1206_lmstudio_settings_ttl_revert.md](docs/issues/1206_lmstudio_settings_ttl_revert.md)
