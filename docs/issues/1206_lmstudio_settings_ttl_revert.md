# LM Studio が設定ファイルを終了時に上書きする

- 状態: 未解決（回避策あり）
- 起票: 2026-12-06

## 症状

 ~/.lmstudio/settings.json  の  developer.jitModelTTL.ttlSeconds  を外部から 3600 に書き換えても、
LM Studio を再起動・終了すると 300 に戻ることがある。モデル別設定
（ ~/.lmstudio/.internal/user-concrete-model-default-config/ ）も同様に、UI 以外の変更が
アプリ終了時に失われることがある。

## 原因

LM Studio は設定をメモリ上に保持し、終了時にメモリ上の値で file を上書きする。
ファイルの外部変更を検知して再読み込みする仕組みは確認できていない。

## 影響

- JIT TTL を file 編集で運用できず、変更のたびに再起動の順序を管理する必要がある。
- 設定の正本をリポジトリに置いても、ライブ値との同期が自動化できない。

## 回避策

1. 設定を file に書く。
2. アプリを終了し、新しいインスタンスを起動する（新インスタンスが file を読む）。
3. 新インスタンスの終了時に、そのメモリ値が file へ書き戻されることを確認する。
4.  lms ps  の TTL 表示（ 60m / 1h ）でライブ値を確認する。

## 対応案

- LM Studio の UI または API で設定を変更する手順に統一し、その値を  configs/lmstudio/  へ記録する。
- 設定変更を検出してリポジトリのスナップショットを更新する script を用意する。

## 参照

- 現行仕様: [@docs/agents/qwen4.md](../agents/qwen4.md)
- アプリ設定スナップショット:  configs/lmstudio/app-settings.json 
