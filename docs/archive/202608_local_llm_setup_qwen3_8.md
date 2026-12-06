> この文書は Qwen3.8-27B 時点（2026-08）の構築記録です。現行環境は Qwen4-35B-A3B に移行しています。
> アーカイブ: 2026-12-06 に docs/archive/ へ移しました。現行仕様は [@docs/agents/qwen4.md](../agents/qwen4.md) を参照してください。

# 実施済みローカルLLM構築記録

この文書は、現在のUbuntu環境で実際に行った構築内容と確認結果です。一般的な`lms`操作は [@docs/agents/client.md](../agents/client.md) を参照してください。

## 環境

- OS: Ubuntu 24.04.4 LTS
- GPU: NVIDIA GeForce RTX 4080
- VRAM: 16,376 MiB
- NVIDIA Driver: 595.84
- CUDA: 13.2
- LM Studio: 0.4.21+2
- OpenCode: 1.18.18

## LM Studio

AppImageは次へ配置しました。

```text
~/Applications/LM-Studio-0.4.21-2-x64.AppImage
```

Ubuntuのアプリ検索用desktop entry:

```text
~/.local/share/applications/lm-studio.desktop
```

AppImage実行に必要なFUSEは次で導入しました。

```bash
sudo apt install -y libfuse2t64
```

`lms` CLIは導入済みです。CLIのPATHはユーザーの`.profile`と`.bashrc`に登録されています。

```bash
lms --help
```

## GGUF登録

元ファイル:

```text
resources/Qwen3.8-27B-Q4_K_M.gguf
```

サイズは16,810,714,336 bytesです。LM Studioへハードリンクで登録しました。

登録先:

```text
~/.lmstudio/models/lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf
```

元ファイルと登録先は同じinodeで、16 GBのコピーは作成されていません。

model key:

```text
qwen3.8-27b
```

## ロード実績

次の条件でロードに成功しました。

```bash
lms load qwen3.8-27b \
  --context-length 16384 \
  --gpu 0.50 \
  --identifier qwen3.8-27b \
  --yes
```

`lms ps` では16.81 GB、context 16,384として表示されます。

実測時のGPU使用量:

- GPU全体: 約13.3 GiB / 16,376 MiB
- llama-server: 約10.1 GiB
- デスクトップ等: 残りの約3.2 GiB

`--estimate-only` は複数のoffload率で15.66 GiBを表示し、ConfidenceはLOWでした。この環境では、最終判断に `nvidia-smi` の実測値を使います。

## ターミナル推論

APIサーバーを使わず、`lms chat` で推論できることを確認しました。

```bash
lms chat qwen3.8-27b --reasoning off
```

一回だけの確認:

```bash
lms chat qwen3.8-27b \
  --reasoning off \
  --prompt "2+2を計算してください。答えだけ答えてください。"
```

結果は`4`でした。

## OpenCode接続

LM Studioプロバイダはグローバルの`~/.config/opencode/opencode.json`に登録しています。プロジェクト設定には既定モデルを設定していません。

OpenCodeで使う場合:

```bash
lms server start
opencode --model lmstudio/qwen3.8-27b
```

OpenCodeから`2+2`を送信し、`4`が返ることを確認しました。

## 現在の運用上の注意

- AppImageは`lms` daemonを使う間は起動しておきます。
- `lms chat`には`lms server start`は不要です。
- OpenCodeには`lms server start`が必要です。
- OS再起動後はモデルを再ロードする必要があります。
- QwenをOpenCodeの既定モデルにはしていません。
