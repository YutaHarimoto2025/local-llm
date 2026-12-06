# 第三のローカル推論バックエンド feat.hari

- 状態: Phase 0 完了。実装と実測は docs/agents/original.md へ移行済み
- 起票: 2026-12-07
- 正本: [@docs/agents/original.md](../agents/original.md)

## 目的

最新の llama.cpp を基盤に、LM Studio と YASAKANI の長所を取り入れた独立バックエンドを追加する。
既存の学習済み Qwen4-35B-A3B と vision projector を共用し、エンジン設定と実行制御の改善で
速度・品質・安定性を上げる。LM Studio と YASAKANI は削除せず、比較基準として維持する。

表示名は Qwen4-35B-A3B Q4_K_M llama.cpp (local) feat.hari、内部 ID は original とする。
モデル ID は original/qwen4-35b-a3b を候補とする。

## スコープ外

モデルの事前学習、Fine-tuning / LoRA、独自量子化方式、CUDA カーネルの大規模改修、
推論エンジンの全面再実装、独自ドラフトモデルの学習。

## 実装境界

共通 GPU Resource Manager の汎用化は別 Agent が担当している。こちらの作業は
次の境界を守る。

- 共通制御層（manager、daemon、キュー、退避、DRAINING、TTL）を変更しない。
- 独自側で実装するのは llama.cpp のロード・アンロード、ヘルスチェック、
  対応機能の宣言、LoadProfile、プロファイル別 GPU 必要容量、実効コンテキストと並列数の通知、
  バックエンド固有の設定変換に限る。
- 共通インターフェースが未完成の間は worktree と独立ビルドで進め、
  完成後に Adapter 追加方式で統合する。
- 常駐 LLM は全バックエンドで最大1つ、という既存の排他グループを維持する。

### Adapter 追加点

共通化が進行中の GPU RM は、バックエンドごとに次の要素を要求する形になっている。

- name、PROFILES、HEADROOM_MB
- health()、loaded()
- profiles(lease)、load(lease, profile)、unload(lease)
- suspend(lease)、resume(lease)、effective(lease)

独自実装は OriginalAdapter を1つ追加し、llama-server の起動・停止・ヘルスチェック・
プロファイル選択だけを担当する。共通の fit 判定、キュー、退避、TTL は再利用する。
共通インターフェースが固まるまでは adapters.py と manager.py を編集しない。

## Phase 0 の調査結果（2026-12-07）

### 上流の対応状況

| 項目 | 確認結果 |
|---|---|
| Qwen4 アーキテクチャ | general.architecture は qwen4exp。2026-08-27 の PR #27742 で qwen4exp として本流に入り、2026-12-03 の PR #33626（model: qwen4、マージ 74e7f44）で正式名とチャットテンプレートが追加された |
| 現在の master | 845648f8a0a74c018feeb2209df046b16cb7522a（2026-12-07 時点で取得） |
| GGUF / vision | 既存の Q4_K_M と mmproj-BF16 をそのまま使える。LM Studio の同梱エンジンは llama.cpp 2.86.0 |
| Gated DeltaNet | 再帰状態を持つ。マルチシーケンス分割時の状態復元に既知の問題があり、Issue #28019 で rollback 対象外の扱いが議論されている |
| 異種2GPU | layer split と tensor-split で対応。PCIe 接続、NVLink なし |
| Unified KV / Prefix Cache | llama.cpp の --kv-unified とプロンプトキャッシュで対応 |
| 長コンテキスト | 384K は KV 量子化と層分散の組み合わせで成立する見込み。実測が必要 |
| 並列 | llama-server の連続バッチで対応。KV は共有 |
| MTP | nextn 層を持つ GGUF がある。384K では KV 確保に失敗する既知の制約があり、通常運用の前提にしない |
| N-gram 投機 | ngram-simple / ngram-map / ngram-mod が上流にある。ngram-mod はドラフトモデル不要 |
| MoE Expert Cache | PR #29887（2026-10-07）。GPU 上の層で experts がホスト RAM にある場合だけ効く。全層 GPU 常駐の本案では効果が限定的 |
| 自動配置 | fit / -ngl / -ot による自動配置。VRAM 余裕に応じた調整は自前で行わない |
| Tool Calling / reasoning parser | OpenAI 互換サーバーとチャットテンプレートで対応。Qwen4 のテンプレートは PR #33626 に含まれる |

参照:

- https://github.com/ggml-org/llama.cpp/pull/33626
- https://github.com/ggml-org/llama.cpp/pull/27742
- https://github.com/ggml-org/llama.cpp/issues/28019
- https://github.com/ggml-org/llama.cpp/pull/29887

最新版であることだけを根拠に採用しない。ピン留めしたコミットで、対象 GGUF と
現在の 2GPU 構成におけるロード・生成・並列・長コンテキストを実機確認してから採用する。

### ビルド環境の要点

- システムの CUDA は 12.4。RTX 4080 は sm_89 で足りるが、RTX 5060 Ti は sm_120 のため
  CUDA 13 系が必要。YASAKANI 用に ~/opt/cuda-13.2 が既にある。
- 1つのバイナリで両 GPU を使うには CUDA 13.2 で CMAKE_CUDA_ARCHITECTURES=89;120a を指定する。
  システム全体の CUDA 設定は変更しない。
- ユーザー領域の CUDA 13.2 には cuBLAS と nvml.h が欠けていた。cuBLAS は
  nvidia-cublas 13.2.2.2 の wheel を ~/opt/cuda-13.2/cublas に展開してヘッダとライブラリを
  リンクし、nvml.h はシステムの CUDA 12.4 からリンクした。システムの CUDA は変更していない。
- ビルド先、ログ、設定、systemd ユニットは既存バックエンドと分離する。
- 上流コミットは 845648f8a0a74c018feeb2209df046b16cb7522a に固定し、
  scripts/build_llama_cpp_feat_hari.sh に再現手順を記録する。
- ビルド成功。llama-server 1.1.1-dev（commit 845648f）が
  ~/opt/llama.cpp-feat-hari/build-feat-hari/bin/llama-server に生成された。
  --list-devices で CUDA0: RTX 4080、CUDA1: RTX 5060 Ti の2枚を認識した。
- 2026-12-07 時点は LM Studio が両 GPU に常駐しているため、モデルのロード確認は未実施。
  ロード試験には既存バックエンドの退去が必要で、通常運用への影響を確認してから行う。

### 初期プロファイル候補

LM Studio の 38:62 を初期比較候補とし、最適値は独立に実測する。

| 項目 | 初期値 |
|---|---|
| context | 393216（384K） |
| parallel | 4（測定用に 1 も許可） |
| GPU | RTX 4080 + RTX 5060 Ti |
| split | layer、tensor-split 38:62 を起点 |
| KV | q4_0 / q4_0、unified |
| Flash Attention | 有効 |
| Prefix Cache | 有効 |
| batch / ubatch | 1024 / 256 を起点に、単一リクエスト性能を優先して削減しない |

VRAM 逼迫時は共通 GPU RM がコンテキストと並列数を段階的に下げる。並列数の下限は2。
プロファイルごとの GPU 必要容量は実測して LoadProfile に登録する。

## 開発フェーズと完了条件

| Phase | 内容 | 完了条件 |
|---|---|---|
| 0 | 上流調査、コミット固定、ビルド手順 | 対象 GGUF のロードと基本生成を実機で確認 |
| 1 | 未改修 llama.cpp のベースライン | LM Studio / YASAKANI / 未改修版の同一条件比較 |
| 2 | 投機的デコードの候補評価 | ngram 系、MTP、DFlash2 の採否を実測で判断 |
| 3 | 投機的デコードの適応制御 | 実タスクの総処理時間が改善した場合だけ採用 |
| 4 | Phase-aware Sampling | 思考と回答で別サンプリングを適用し、品質とループ率を比較 |
| 5 | 長コンテキストと VRAM 効率 | 384K / 4並列を維持したまま速度と VRAM を改善 |

各フェーズで Smoke、Quick、Full を分ける。Quick は品質50問の一部ではなく、
調整用12問と小規模 Agent タスクで行う。機能採用時は最終50問を実行する。

## 採用判断

未改修版または直前の採用構成と比較し、正答率、タスク成功率、完了時間、スループット、
Prefill、Decode、Prefix Cache、思考効率、ループ率、VRAM、最大コンテキスト、ロード安定性、
保守コストを総合する。速度だけ、または品質だけの改善では自動採用しない。
統計的に判断できない場合は暫定結果とし、通常運用の既定にしない。

## 未確定事項

- 共通 GPU RM の Adapter インターフェース確定時期。確定まで統合しない。
- 384K / 4並列での実測 VRAM。38:62 が上限とは限らない。
- MTP を 384K で使う余地があるか。KV 量子化を強める案は品質影響を含めて評価する。
- Gated DeltaNet の再帰状態と Prefix Cache / 投機的デコードの整合性。
- ngram-mod が実 Agent タスクで総処理時間を短縮するか。定型出力だけで判断しない。
- 実機ロード試験の実施時期。LM Studio を退去させる必要があるため、利用者の合意を得てから行う。
