# プロジェクト概要

このリポジトリは、Ubuntu 上の LM Studio で Qwen4-35B-A3B を動かし、OpenCode と
直接 CLI から共有するためのクライアント、ベンチマーク、GPU 資源管理を管理します。
本書はリポジトリ全体の概要と、正本の所在を示します。

## 構成

| パス | 役割 |
|---|---|
|  src/local_llm/client.py  | OpenAI 互換 API クライアント（ストリーミング、画像、統計） |
|  src/local_llm/gpu.py  | GPU Resource Manager への共有リース |
|  src/local_llm/cli.py  |  local-llm  コマンド |
|  src/local_llm/benchmark.py  | 品質・並列・VRAM 測定 |
|  benchmarks/quality/  | 固定50問の最終評価セットと調整用12問 |
|  src/local_llm/reasoning/  | 推論ループ検出、検出器評価、reasoning-efficiency |
|  src/local_llm/instructions.py  | 反ループ指示・日本語出力指示の読み込み |
|  src/local_llm/gpu_rm/  | GPU Resource Manager 本体（デーモンと CLI） |
|  scripts/build_llama_cpp_feat_hari.sh  | feat.hari 用 llama.cpp の固定ビルド |
|  configs/  | 設定の正本 |
|  scripts/  | 環境検証とベンチマーク補助 |
|  benchmarks/results/  | 測定記録（JSON / Markdown） |

## 設定の正本

| 項目 | 場所 |
|---|---|
| GPU RM ジョブ定義 |  configs/gpu-rm.toml  |
| gpu-rm systemd ユニット |  configs/systemd/gpu-rm.service  （ ~/.config/systemd/user/gpu-rm.service  から symlink） |
| 直接 API 既定値 |  configs/local-llm.toml  |
| 受付プロキシ |  local-llm-proxy@lmstudio （1240） / local-llm-proxy@yasakani （8766） |
| 推論ループ閾値 |  configs/reasoning-benchmark.toml  |
| 指示文の正本 |  configs/prompts/  |
| 指示の許可リスト |  configs/reasoning-policy.json  |
| LM Studio 設定スナップショット |  configs/lmstudio/  |
| ベンチマーク結果 |  benchmarks/results/  |

LM Studio のライブ設定（ ~/.lmstudio/settings.json  とモデル別設定）はアプリが管理します。
変更は LM Studio の UI または API で行い、変更後に  configs/lmstudio/  のスナップショットを更新します。
設定ファイルを外部から直接書き換えても、アプリ終了時にメモリ上の値で上書きされます。

## ドキュメント

-  docs/agents/ : 実装・運用上の正本。本 directory。
-  docs/humans/index.html : 人間向けの要点。詳細は正本へリンクします。
-  docs/open/ : 将来入れたい機能の構想・設計案。正本ではありません。
-  docs/issues/ : 実装中に後回しにした事項と、直近で対処する課題。正本ではありません。
-  docs/archive/ : 完了した課題と旧版の記録。参照時は現行仕様と区別します。

配置と参照の規則は [@docs/agents/docs_management.md](docs_management.md) に従います。

## 運用ポリシー

-  lms  と標準的な Linux コマンドを優先し、不要な wrapper script を追加しない。
- モデル本体（GGUF）は Git 管理しない。ローカル実行用の資産として扱う。
- 思考エフォートは LM Studio と feat.hari で off / high、YASAKANI で off / low / high を指定できます。
- GPU 計算を優先する。 ResourceBusy / Preempted  は再試行せず、呼び出し元で処理する。
- 変更後は  local-llm benchmark --quick  で品質と速度の退行を確認する。
- テストは  PYTHONPATH=src python3 -m pytest -q tests  で実行する。

## 個別仕様

- モデルと LM Studio の構成: [@docs/agents/qwen4.md](qwen4.md)
- GPU 資源管理: [@docs/agents/gpu_rm.md](gpu_rm.md)
- 直接 API と CLI: [@docs/agents/client.md](client.md)
- ベンチマークと環境検証: [@docs/agents/benchmark.md](benchmark.md)
- 推論ループ検出と reasoning-efficiency: [@docs/agents/reasoning_efficiency.md](reasoning_efficiency.md)
- YASAKANI バックエンド: [@docs/agents/yasakani.md](yasakani.md)
- Phase別サンプリングの実現性: [@docs/agents/phase_sampling.md](phase_sampling.md)
- 第三バックエンド feat.hari: [@docs/agents/original.md](original.md)
