# リポジトリ運用指示

## 対象範囲

- このリポジトリは、Ubuntu上でBashとLM Studioを使ったローカルLLM運用を管理します。
- 実装・運用の正本は `docs/agents/` に置きます。入口は [@docs/agents/project.md](docs/agents/project.md) です。
- 人間向けの要点は [@docs/humans/index.html](docs/humans/index.html) にまとめ、詳細は `docs/agents/` を参照させます。
- 将来の構想は `docs/open/`、直近の課題は `docs/issues/`、完了した記録は `docs/archive/` に置きます。
- 文書の配置と参照規則は [@docs/agents/docs_management.md](docs/agents/docs_management.md) に従います。リポジトリ内の文書を指すときは `@docs/...` を表示名にし、リンク先は書いたファイルからの相対パスにします。
- モデル本体はGit管理しません。GGUFファイルはソースコードではなく、ローカル実行用の資産です。

## OpenCodeの方針

- ユーザーが明示的にモデルを選択しない限り、既定モデルやプロバイダのモデル一覧を固定しません。
- OpenCodeの設定とLM Studioのモデル管理を分離します。
- OpenCodeの設定を変更する前に、LM Studio APIの利用可能性を確認します。

## 変更時の方針

- `lms` と標準的なLinuxコマンドを優先し、不要なwrapperスクリプトを追加しません。
- モデルキー、識別子、GPU offload率、context lengthは`lms`の引数または環境変数で指定します。
- シェルスクリプトを追加した場合は、変更後に `bash -n` で検証します。

## ベンチマーク報告

- 測定結果は  docs/report/  の総合報告に章として追加し、 index.html  から辿れるようにします。
- 生成は  scripts/generate_benchmark_report.py  を使います。手順は [@docs/report/README.md](docs/report/README.md) にあります。
- 古い報告や統合前の個別報告は  docs/report/archive/  へ移し、 index.html  のアーカイブ欄から参照を残します。
- 報告には測定条件、生データのパス、未測定・未確定の範囲を明記します。

## ローカル LLM 委譲

- 直接利用は local-llm コマンド（ask / batch / benchmark / status）。
- 思考は off / high のみ。low / xhigh は LM Studio が無視するため指定しない。
- GPU 計算が優先される。ResourceBusy / Preempted は再試行せず呼び出し元で処理する。
- GPU Resource Manager は src/local_llm/gpu_rm にあり、systemd user の gpu-rm が動かす。
- テスト: cd ~/workspace/local-llm && PYTHONPATH=src python3 -m pytest -q tests
- 変更後は local-llm benchmark --quick で品質と速度の退行を確認する。
