# GPU Resource Manager

Qwen4 と GPU 計算が同じ 2 枚の GPU を取り合わないように、VRAM の予約と退避を調停します。
実装は  src/local_llm/gpu_rm/  にあり、systemd user の  gpu-rm  サービスが常駐します。

## ジョブ定義

設定の正本は  configs/gpu-rm.toml  です。デーモンは  GPU_RM_CONFIG  でこのファイルを読みます。

| ジョブ | priority | preemptible | 予約 | 用途 |
|---|---|---|---|---|
| gpu-compute | 100 | false | 要求時に指定 | GA、cuRobo、Isaac Sim などの GPU 計算 |
| qwen4 | 20 | true | 12,000 / 15,600 MiB | 共有ローカル LLM |

priority は大きいほど優先されます。GPU 計算は中断されず、Qwen4 は必要に応じて退避されます。

## 共有リースと退避

- 直接 API はリクエストごとに qwen4 の共有リースを取得します。
- 複数の直接 API 呼び出しは 1 つの予約を共有します。
- GPU 計算の実行中は Qwen4 をロードせず、要求は待機します。待機がタイムアウトすると
  呼び出し元へ  ResourceBusy  を返します。
- GPU 計算が Qwen4 を退避させた場合、実行中のリクエストは  Preempted  になります。
- 計算終了後は次のリクエストで JIT ロードし直します。

## サービス

    systemctl --user status gpu-rm
    systemctl --user restart gpu-rm

ユニットは  configs/systemd/gpu-rm.service  が正本で、 ~/.config/systemd/user/gpu-rm.service 
から symlink しています。ユニットは  PYTHONPATH  と  GPU_RM_CONFIG  をリポジトリへ向けます。
設定を変更した場合は  systemctl --user restart gpu-rm  で再読み込みします。

## CLI

    gpu-rm status
    gpu-rm run --job gpu-compute --vram 12000 -- <command>
    gpu-rm run --job gpu-compute --gpu-count 2 --vram 12000,15600 -- <command>

## 既知の注意点

- LM Studio が再起動した際、旧プロセスの llama-server が VRAM を保持したまま残ることがあります。
  その状態では  lms ps  が空でも  ResourceBusy  になります。
  詳細と対処は [@docs/issues/1206_lmstudio_orphan_llama_server.md](../issues/1206_lmstudio_orphan_llama_server.md)。
- 設定の読み込みは起動時です。  configs/gpu-rm.toml  の変更だけでは反映されません。
