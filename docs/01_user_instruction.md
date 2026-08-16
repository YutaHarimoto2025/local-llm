# LM Studio / `lms` 利用手順

UbuntuでLM Studioを起動し、`lms` CLIからモデルを管理する手順です。モデルの選択とロードはLM Studio側で行い、OpenCodeは必要なときだけAPI経由で利用します。

## 前提

- Ubuntu 22.04 / 24.04
- NVIDIAドライバとNVIDIA GPU
- LM Studio Linux版
- Node.js / npm
- 完了したGGUFファイル

## LM Studioと`lms`を起動

AppImageを起動します。現在の配置先は次のとおりです。

```bash
~/Applications/LM-Studio-0.4.21-2-x64.AppImage
```

`lms`はLM Studioのdaemonを利用するため、`lms load`または`lms chat`を使う間はLM Studioを起動しておきます。

確認:

```bash
lms --help
lms daemon status
```

`lms`が見つからない場合:

```bash
npx lmstudio install-cli
```

インストール後は新しいターミナルを開きます。

## 主なコマンド

```bash
lms ls                 # 登録済みモデル
lms ls --json          # JSON形式でモデル一覧
lms ps                 # ロード済みモデル
lms ps --json          # JSON形式でロード状態
lms status             # LM StudioとAPIサーバーの状態
lms load --help        # ロードオプション
lms chat --help        # ターミナル対話オプション
lms import --help      # GGUF登録オプション
```

## GGUFを登録

登録済みモデルを確認します。

```bash
lms ls
```

未登録のGGUFを元ファイルを残して登録する場合:

```bash
lms import /path/to/model.gguf --hard-link --yes
```

ハードリンクが使えないファイルシステムの場合:

```bash
lms import /path/to/model.gguf --copy --yes
```

主な`lms import`オプション:

- `--hard-link`: 元ファイルを残し、ハードリンクを作る
- `--copy`: 元ファイルを残し、コピーする
- `--symbolic-link`: シンボリックリンクを作る
- `--yes`: import時の確認を自動承認する
- `--dry-run`: 実行せず、処理内容だけ表示する
- `--user-repo <user/repo>`: モデルの分類先を明示する

登録後にmodel keyを確認します。

```bash
lms ls --json
```

## ロード前のメモリ見積もり

`--estimate-only`は実際にはロードしません。

```bash
lms load --estimate-only <MODEL_KEY> \
  --context-length 16384 \
  --gpu max

lms load --estimate-only <MODEL_KEY> \
  --context-length 16384 \
  --gpu 0.75

lms load --estimate-only <MODEL_KEY> \
  --context-length 16384 \
  --gpu 0.50
```

主な`lms load`オプション:

- `--gpu <値>`: `off`、`max`、または`0.0`〜`1.0`。GPU offload率を指定する
- `--context-length <tokens>`: コンテキスト長を指定する
- `--parallel <数>`: 同時推論数を指定する。小さいほどメモリを抑えやすい
- `--ttl <秒>`: 未使用状態が続いたときの自動アンロード時間
- `--identifier <名前>`: APIから参照するロード済みモデル名
- `--estimate-only`: 実ロードせず、メモリだけ見積もる
- `--yes`: ロード確認を自動承認する
- `--speculative-draft-mtp`: 対応モデルでDraft MTPを有効にする
- `--speculative-draft-simple`: 対応モデルでDraft Simpleを有効にする

1日は`86400`秒です。

```bash
lms load <MODEL_KEY> --ttl 86400
```

## モデルをロード

モデルキーを明示してロードします。

```bash
lms load <MODEL_KEY> \
  --context-length 16384 \
  --gpu 0.50 \
  --identifier <MODEL_IDENTIFIER> \
  --ttl 86400 \
  --yes
```

`--identifier`はモデル選択ではなく、ロード後のAPI上の名前です。複数モデルを使う場合は、モデルごとに異なる識別子を指定します。

```bash
lms load model-a --identifier model-a
lms load model-b --identifier model-b
```

状態確認:

```bash
lms status
lms ps
nvidia-smi
free -h
```

## ターミナルで対話する

`lms chat`はAPIサーバーを使わず、LM Studio daemon経由でモデルと対話します。

```bash
lms chat <MODEL_KEY> --reasoning off
```

主な`lms chat`オプション:

- `--prompt <質問>`: 一度だけ質問して終了する
- `--system-prompt <指示>`: システムプロンプトを指定する
- `--reasoning on|off`: 推論モードを切り替える
- `--stats`: 生成統計を表示する
- `--ttl <秒>`: チャット終了後のモデル保持時間を指定する
- `--yes`: チャット開始時の確認を自動承認する

例:

```bash
lms chat <MODEL_KEY> \
  --reasoning off \
  --prompt "2+2を計算してください。答えだけ答えてください。"
```

## アンロード

指定した識別子のモデルを解放します。

```bash
lms unload <MODEL_IDENTIFIER>
lms server stop
```

すべて解放する場合:

```bash
lms unload --all
```

## APIサーバー

OpenCodeやcurlなどHTTP APIを使う場合だけ、APIサーバーを起動します。`lms chat`には不要です。

```bash
lms server start
lms server status
lms server stop
```

標準API URL:

```text
http://127.0.0.1:1234/v1
```

API確認:

```bash
curl --fail http://127.0.0.1:1234/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "<MODEL_IDENTIFIER>",
    "messages": [
      {"role": "user", "content": "2+2を計算してください。答えだけ答えてください。"}
    ],
    "temperature": 0,
    "max_tokens": 64
  }'
```

## OpenCodeで任意選択する

OpenCodeの既定モデルは変更していません。APIサーバーとモデルを準備した後、明示的に選択します。

```bash
opencode --model lmstudio/<MODEL_IDENTIFIER>
```

## 日常運用

起動:

```bash
~/Applications/LM-Studio-0.4.21-2-x64.AppImage
lms load <MODEL_KEY> --context-length 16384 --gpu 0.60 --identifier <MODEL_IDENTIFIER> --ttl 86400 --yes
or 
lms load --context-length 16384 --gpu 0.60 --ttl 86400 --yes
```

OpenCodeを使う場合:

```bash
lms server start
opencode --model lmstudio/<MODEL_IDENTIFIER>
```

終了:

```bash
lms unload <MODEL_IDENTIFIER>
```

GPU/RAM監視:

```bash
watch -n 1 nvidia-smi
watch -n 1 free -h
```
