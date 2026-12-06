# Phase 1: GPU排他制御の実測（2026-12-06）

各ケースは実GPUで実行した。最終の連続実行は6/6 PASSし、結果は
 20261206_phase1_exclusive.json  に保存した。
後続の再試験では、GPU0の空き減少によりLM Studioの再ロードが失敗した。
下表は最終実行の結果である。

| ケース | 結果 | 主な実測値 |
|---|---|---|
| LM Studio推論中 → YASAKANI | PASS | YA待機・LM2待機・draining=true。LM1 21.83s、YA 33.95s、LM2 106.95s |
| YASAKANI推論中 → LM Studio | PASS | LM待機。YA1 16.46s、LM 88.06s |
| 複数Agent同時要求 | PASS | YASAKANI 3件が約14.2sで完了、常駐は最大1 |
| キャンセル | PASS | Cancelled、非residentリースなし |
| 例外 | PASS | 接続失敗後に非residentリースなし |
| 高優先度GPU計算 | PASS | compute 12.64s、LLMはPreempted 2.04s、復旧4.77s |
| 孤立プロセス回帰 | PASS | adopt-qwen4を検出し、YASAKANI要求時に解放 |

## 制約

- LM Studioはgpu-rmのcgroup外で起動する必要がある。cgroup内にあるとgpu-rm再起動でアプリも停止する。
- GPU0の空きが約12.5GBを下回ると、LM Studioの2GPU分割ロードが失敗する。
  これは排他制御の不具合ではなく、既存の0.38/0.62分割とデスクトップ使用量によるVRAM不足である。
- Phase 1のコード修正と6ケースの連続実行は完了している。
