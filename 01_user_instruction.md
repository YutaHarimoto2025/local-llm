# ローカル LLM 利用手順（現行）

Qwen4-35B-A3B を LM Studio で動かし、OpenCode と直接 CLI の両方から利用する手順です。
構築・設定値の詳細は `04_qwen4-35b-a3b.md` を参照してください。

## 起動

AppImage を起動します。ログイン時は autostart で自動起動し、API サーバーも同時に立ち上がります。

```bash
~/Applications/LM-Studio-0.4.30-2-x64.AppImage --no-sandbox
lms server status
```

`lms` が LM Studio の daemon に接続できない場合は、AppImage が起動しているか確認します。

## モデルの状態確認

```bash
lms ls                  # ディスク上のモデル
lms ps                  # ロード済みモデル
lms unload --all        # 全モデルをアンロード
```

モデルは JIT ロードです。未ロードでも API リクエストで自動的にロードされます（数秒）。
3600 秒（1 時間）アクセスがないとアンロードされます。

## ロード設定

モデル別設定に保存済みです。手動でロードする場合も同じ設定が使われます。

```bash
lms load qwen4-35b-a3b --context-length 393216 --parallel 4 --yes
```

## 直接 API（local-llm）

任意のディレクトリから利用できます。

```bash
local-llm status
local-llm ask "この関数の計算量を説明して"
local-llm ask --effort off "このJSONを整形して"
local-llm ask --effort high --file input.py "このコードの問題点を列挙して"
local-llm ask --image screenshot.png "エラーメッセージを抽出して"
local-llm batch tasks.json --parallel 4
local-llm benchmark --quick
```

- `--effort` は `off` と `high` のみ。low/xhigh は LM Studio が無視します。
- `--json` で回答と統計（トークン数、TTFT、速度）を分離できます。
- 標準入力にも対応します。

## GPU 資源管理

Qwen4 と GPU 計算は GPU Resource Manager が調停します。

```bash
gpu-rm status
gpu-rm run --job gpu-compute --vram 12000 -- <command>
```

GPU 計算が優先され、実行中は Qwen4 が退避されます。直接 API は GPU 計算中に
待機し、タイムアウトすると `ResourceBusy` を返します。

## トラブルシューティング

```bash
lms ps
gpu-rm status
local-llm status --json
systemctl --user status gpu-rm
```

- `gpu resource manager unavailable`: `systemctl --user restart gpu-rm`
- `ResourceBusy`: GPU 計算の終了を待つ。無制限の再試行はしない
- `Preempted`: GPU 計算によりモデルが退避された。計算終了後に再実行する
- 応答が遅い: `lms ps` で TTL 切れによる再ロードが起きていないか確認する

## 関連ドキュメント

- `04_qwen4-35b-a3b.md` 現行構成の仕様と実測値
- `README.md` クライアント、ベンチマーク、GPU Manager の概要
- `02_local_llm_setup.md` Qwen3.8 時点の旧記録
