# GPU Resource Manager

Qwen4 と GPU 計算が同じ 2 枚の GPU を取り合わないように、VRAM の予約と退避を調停します。
実装は  src/local_llm/gpu_rm/  にあり、systemd user の  gpu-rm  サービスが常駐します。

## ジョブ定義

設定の正本は  configs/gpu-rm.toml  です。デーモンは  GPU_RM_CONFIG  でこのファイルを読みます。

| ジョブ | priority | preemptible | 予約 | 用途 |
|---|---|---|---|---|
| gpu-compute | 100 | false | 要求時に指定 | GA、cuRobo、Isaac Sim などの GPU 計算 |
| qwen4 | 20 | true | 11,500 / 15,000 MiB | LM Studio の共有ローカル LLM |
| qwen4-original | 20 | true | 10,350 / 15,100 MiB | feat.hari の llama.cpp |
| qwen4-yasakani | 20 | true | 15,150 MiB | YASAKANI 0.6.6（5060 Ti 単体） |

priority は大きいほど優先されます。GPU 計算は中断されず、Qwen4 は必要に応じて退避されます。

## 共有リースと退避

- 直接 API はリクエストごとに qwen4 の共有リースを取得します。
- 複数の直接 API 呼び出しは 1 つの予約を共有します。
- GPU 計算の実行中は Qwen4 をロードせず、要求は待機します。待機がタイムアウトすると
  呼び出し元へ  ResourceBusy  を返します。
- GPU 計算が Qwen4 を退避させた場合、実行中のリクエストは  Preempted  になります。
- 計算終了後は次のリクエストで、選択されたプロファイルを明示的にロードし直します。

## 動的ロードプロファイル

VRAM が足りない場合に備え、ロード構成を共通層で選択します。LM Studio 専用の処理ではありません。

- 共通層: GPU ごとの実空き VRAM 取得、プロファイルの選択、安全余裕の判定、
  ロード失敗時の解放と下位プロファイルへのフォールバック、job 単位のロード直列化。
- Adapter:  profiles(lease)  で候補を優先順に返し、 load(lease, profile)  と
   unload(lease)  を実装します。実効コンテキストは  effective(lease)  で返します。
- プロファイルは  src/local_llm/gpu_rm/profiles.py  の LoadProfile（名前、コンテキスト、
  並列数、GPU 別必要量、実測性能）で表します。
- 選択は「必要量 + 安全余裕」を満たす最も上位の構成です。全滅した場合は理由を返します。
- 推論中のモデルは再ロードしません。余裕が戻れば次回ロードで上位に復帰します。
- 選択結果は  local-llm status  と gpu-rm の journal に  profile=...  として出ます。
- 実効プロファイルはコンテキスト容量だけでなく並列数も照合します。
  feat.hari は  /props  の  n_ctx  と  total_slots  を使い、384K/2 と 384K/4 を区別します。
- nvidia-smi が失敗した場合は GPU 情報を 0 や全空きとして扱いません。新規リースを許可せず、
  5秒間隔で再試行します。同じ例外のログは1回に抑え、復旧後は自動で通常動作へ戻ります。
- feat.hari の安全余裕は GPU0 128 MiB、GPU1 64 MiB です。デスクトップの変動で
  384K/4 が収まらない場合は下位プロファイルへ落ちます。
- LM Studio 256K/4 の実測は GPU0 11,414 MiB、GPU1 14,956 MiB です。予約値は
  11,500 / 15,000 に修正しました。それでも現在のデスクトップ空きでは収まらないため、
  LM Studio を使うにはGPU0の空きを増やす必要があります。

LM Studio の候補は 384K/4、384K/2、320K/4、288K/4、256K/4 です。
384K/3 は実測で VRAM が増えたため除外しています。YASAKANI は 512K/1 の 1 候補です。
feat.hari は 384K/4、384K/3、384K/2、320K/4、288K/4、256K/4 を持ちます。
384K/4 の実測は GPU0 約 10.6 GiB、GPU1 約 15.1 GiB（mmproj は CPU）です。
ジョブ予約は最小プロファイルにし、ロード時に実空きへ合わせて上位を選びます。
予約を最大値にすると、デスクトップ使用量が増えたときに admission が通らず、
下位プロファイルへ落ちられません。LM Studio と YASAKANI の予約も最小値に揃えています。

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

- REST API が応答しないときに  lms ps  へフォールバックしてはいけません。
   lms ps  は未起動の LM Studio を起動するため、GPU RM の監視ループから呼ぶと
  クラッシュループになります。詳細と復旧手順は
  [@docs/issues/1208_lmstudio_crash_loop.md](../issues/1208_lmstudio_crash_loop.md) を参照します。

- LM Studio が再起動した際、旧プロセスの llama-server が VRAM を保持したまま残ることがあります。
  その状態では  lms ps  が空でも  ResourceBusy  になります。
  詳細と対処は [@docs/issues/1206_lmstudio_orphan_llama_server.md](../issues/1206_lmstudio_orphan_llama_server.md)。
- 設定の読み込みは起動時です。  configs/gpu-rm.toml  の変更だけでは反映されません。
- モデル未ロード時に複数リクエストが同時に届くと、LM Studio の JIT ロードが二重に走り、
  2 つ目のモデルが  unable to allocate CUDA0 buffer  で失敗していました。
  qwen4 は  needs_load = true  とし、GPU RM が job 単位で直列に明示ロードします。
- 384K/4 の実測ピークは GPU0 約 15.0 GiB、GPU1 約 15.1 GiB（36:64）。
  デスクトップの使用量が増えると下位プロファイルが選ばれます。
