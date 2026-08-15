# リポジトリ運用指示

## 対象範囲

- このリポジトリは、Ubuntu上でBashとLM Studioを使ったローカルLLM運用を管理します。
- 利用者向けの `lms` コマンドと日常運用については docs/01_user_instruction.md を参照します。
- モデル本体はGit管理しません。GGUFファイルはソースコードではなく、ローカル実行用の資産です。

## OpenCodeの方針

- ユーザーが明示的にモデルを選択しない限り、既定モデルやプロバイダのモデル一覧を固定しません。
- OpenCodeの設定とLM Studioのモデル管理を分離します。
- OpenCodeの設定を変更する前に、LM Studio APIの利用可能性を確認します。

## 変更時の方針

- `lms` と標準的なLinuxコマンドを優先し、不要なwrapperスクリプトを追加しません。
- モデルキー、識別子、GPU offload率、context lengthは`lms`の引数または環境変数で指定します。
- シェルスクリプトを追加した場合は、変更後に `bash -n` で検証します。
