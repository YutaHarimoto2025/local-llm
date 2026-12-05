# LM Studio 設定の記録

ここにあるのは、アプリが管理する設定のスナップショットです。
LM Studio 本体は ~/.lmstudio/ のファイルを直接読み書きするため、
ライブ設定の正本はアプリ側にあります。変更は LM Studio の UI または API で行い、
変更後にこの記録を更新してください。

- model-defaults-qwen4.json: Qwen4 のロード設定（384K、4並列、q4_0 KV、40:60）
- http-server-config.json: API サーバー設定（127.0.0.1:1234、自動起動）

idle TTL は開発者設定（`~/.lmstudio/settings.json` の `developer.jitModelTTL`）で 3600 秒にしている。
