# YASAKANI: 第二のローカル推論バックエンド

YASAKANI v0.6.6 を、LM Studio 版 Qwen4-35B-A3B と併存させる形で導入した記録です。
現行の正本はこの文書で、数値は実測後に追記しています。未測定は「未測定」と明記します。

## 結論

YASAKANI は **5060 Ti 単体・単一リクエスト専用**のバックエンドです。
Qwen4 のエンジンには 2GPU 分散と並列推論の実装がないため、LM Studio の
「2GPU・384K 共有・4並列」と同等の構成は原理的に作れません。

| 項目 | LM Studio | YASAKANI |
|---|---|---|
| GPU | 4080 + 5060 Ti（層分割 0.38/0.62） | 5060 Ti 単体（`--device 1`） |
| 量子化 | Q4_K_M（約 4.8 bpw） | Speed-Light 12GB v2（約 2.2 bpw） |
| コンテキスト | 393,216 共有 | 524,288（単一リクエスト） |
| 並列 | 4 | 1 |
| 思考エフォート | off / high（low・xhigh は on へフォールバック） | off / low / high / xhigh（4段階が別実装） |
| KV | Q4_0（Unified） | RotG4 + FP8 Indexer |
| 投機的デコード | なし（MTP 無効） | DFlash2 + Hybrid Lookup |
| PLE（38 GiB の N-gram 表） | GPU/CPU 常駐 | ホスト RAM へ退避（GPU 0 GiB） |

量子化が違うため、品質の差はエンジン差と量子化差に分離できません。
比較できるのは速度・VRAM・長コンテキスト耐性・機能の有無です。

## 根拠（ソースで確認した制約）

- 2GPU 分散なし:  `include/yskn_qwen4_abi.h`  の `yskn_q4_create_params` は
  `int32_t device` を1つだけ持つ。TP の `yskn_open_tp()` は  `include/yskn_abi.h` 
  （Qwen3.8-27B / Inkling-2 系）にのみ存在する。
- 並列なし: 同ヘッダに `Single-request serialized` と明記。multi-stream の
  `yskn_ms_load/commit/unload` は `yskn_*` ABI 側だけで、`yskn_q4_*` にはない。
- 32GB tier は 16GB カードに載らない（重み 17.92 GiB）。
- off/low/high/xhigh は  `python/yasakani/qwen4_tokenizer.py`  の
  `QWEN4_EFFORT_ALIASES` で別値に解決される。LM Studio のようなフォールバックはない。
- 公式配布バイナリは Windows DLL のみ。Linux は  `libyskn_qwen4.so`  をソースからビルドする。

## ビルド環境

システムの CUDA 12.4 は変更せず、ユーザー領域に CUDA 13.2 を展開しています
（sm_120 = RTX 50 系は CUDA 13 が必要）。

| 項目 | 値 |
|---|---|
| CUDA Toolkit | 13.2.78（ ~/opt/cuda-13.2/usr/local/cuda-13.2 ） |
| ビルド arch | `89-real;120a` |
| ソース |  ~/opt/yasakani-0.6.6 （v0.6.6、コミット e900f938f14ed6f05bd0f1eaee261067ce31b26a） |
| ライブラリ |  ~/opt/yasakani-0.6.6/build/bin/libyskn_qwen4.so  （28 MB） |
| Python |  ~/opt/yasakani-0.6.6/.venv  （yasakani 0.6.6） |
| モデル |  ~/models/qwen4-yasakani  （Speed-Light 12GB v2 + PLE4 + DFlash2 Q8 + Vision Q8） |

再現手順は  scripts/setup_yasakani.sh  にまとめています。sudo は不要です。

## モデル選択の根拠

現在の空き VRAM でプランナ（ `python/yasakani/qwen4_gpu_plan.py` ）を実行した結果です。

| GPU | プロファイル | DFlash2 | 最大 ctx | 推定 VRAM |
|---|---|---|---:|---:|
| 5060 Ti | Speed-Light 12GB | 有 | 524,288 | 15.45 GiB |
| 5060 Ti | Quality 16GB | 無 | 32,768 | 15.83 GiB |
| 4080 | Speed-Light 12GB | 有 | 24,576 | 12.77 GiB |
| 4080 | Speed-Light 12GB | 無 | 131,072 | 12.60 GiB |

4080 はデスクトップが 3 GB 前後を消費するため、DFlash2 を有効にすると 24K まで落ちます。
16GB カードで 512K を取れるのは 5060 Ti + Speed-Light 12GB の組み合わせだけです。

## GPU Resource Manager との統合

両バックエンドは排他グループ `qwen4` に入ります。優先度は同等（20）です。

- **同時に常駐するのは 1 つだけ。** 同じグループの別ジョブが VRAM を要求すると、
  常駐側は idle のときだけ退去します（`releasable` フラグ）。
- **計算中は退去しません。** リースが動いている間は後続の load 要求が待機します。
- GPU 計算（priority 100）は従来どおり両方を退去させます。
- YASAKANI は 3600 秒 idle でアンロードします（TTL）。LM Studio は自前の TTL に任せます。
- YASAKANI のライフサイクルは systemd ユーザーユニット
  `yasakani-serve.service` で、gpu-rm が必要時に start / stop します。
  起動は  scripts/yasakani_serve.py  経由で、Linux の TIME_WAIT による再起動失敗を避けます。

設定は  configs/gpu-rm.toml  の `[jobs.qwen4-yasakani]` です。VRAM 予約値は
実測後に確定します（それまでは暫定値）。

## CLI・API

```bash
local-llm ask --backend yasakani "質問"
local-llm ask --backend lmstudio "質問"
local-llm batch tasks.json --backend yasakani
local-llm benchmark --backend all --quick
local-llm serve --backend yasakani     # 外部エージェント用の受付プロキシ (8766)
local-llm serve --backend lmstudio     # 同 (1240)
```

Python:

```python
from local_llm import LocalLLMClient
client = LocalLLMClient(backend="yasakani")
print(client.ask("...").text)
```

外部エージェント（OpenCode 等）はバックエンドのポートではなく受付プロキシへ接続します。
プロキシがリクエストごとに GPU リースを取得するため、常駐の入れ替えと GPU 計算の
優先が保証されます。`local-llm serve` を経由しない直接接続は、この保証を迂回します。

## 確認状況

2026-12-06 17:50 時点の実測です。

| 項目 | 状態 |
|---|---|
| ビルド | 完了（CUDA 13.2、sm_89/120a） |
| モデル取得 | 完了。  yasakani verify  で14ファイル一致、任意10ファイルは未取得 |
| 512Kロード | 完了。  VRAM 14.59 GiB、ホストPLE 9.83 GiB |
| テキスト・日本語 | 完了 |
| Vision | 完了（赤画像を Red と認識） |
| Tool Calling | 完了（get_weather を city=Osaka で呼び出し） |
| ストリーミング | 完了（57チャンク） |
| 複数ターン | 完了 |
| キャンセル | 完了（サーバーはhealthyを維持） |
| off / low / high / xhigh | 4段階とも応答。reasoning_content の長さは変化したが、品質比較は未実施 |
| アイドル切替 | LM Studio → YASAKANI → LM Studio を実機で確認 |
| 実行中共存 | YASAKANI待機の確認まで。切替完了は再試験中 |
| 512K実入力 | 未測定。ロード成功と実処理は別 |
| 速度・品質 | 未測定 |

### 512Kロードの実測

サーバーログの値です。

    plan: P4 (10.84 GiB) | ctx=512K (524,288 tok, rotg4 5760 B/tok, cache=2.884 GiB)
    VRAM=14.56/15.9 GiB free | PLE=q4_pinned (9.84 GiB / 36.5 GiB RAM free)
    model ready in 5.0-11.9 s
    VRAM=14.59 GiB | Host PLE=9.83 GiB | DFlash2=ON | HybridLookup=ON

 12GB  というパック名はVRAM使用量の保証ではありません。実測は上記のとおりです。
ロード時間はホストメモリの余裕で大きく変動し、クリーンな状態では5–12秒、スワップが逼迫した状態では188秒でした。

### 長文PrefillとDecode（実測）

単一リクエスト、DFlash2有効、temperature 0、needleを入力中央に置いた確認です。

| 実プロンプト | Prefill tok/s | Decode tok/s | 応答 |
|---:|---:|---:|---|
| 2,738 | 3,271 | 174.6 | 7391 |
| 8,146 | 2,688 | 194.1 | 7391 |
| 32,456 | 2,195 | 128.2 | 7391 |
| 64,878 | 1,980 | 173.7 | 7391 |
| 129,709 | 1,741 | 118.5 | 7391 |

DFlash2 の速度向上は定型出力に偏ります。1〜400の数列を512トークン生成すると
340 tok/s ですが、同じ長さの散文では 79〜98 tok/s です。DFlash2 を無効にすると
定型出力は95〜111 tok/s、散文は88〜97 tok/s でした。ベンチマークでは出力の性質を
揃えないと YASAKANI を過大評価します。

| 253,287 | 1,465 | 104.4 | 7391 |
| 506,540 | 1,123 | 83.8 | 7391 |

512K設定で506,540トークンの実入力を処理し、中央に置いたneedleを正しく参照しました（451秒、Prefill 1,123 tok/s、Decode 83.8 tok/s）。
VRAMはGPU1使用15,187 MiB / 空き664 MiB、ホストRAMは約36 GiB使用でした。
Prefillは入力長とともに単調に低下し、Decodeは84–194 tok/sの範囲でした。
先頭・末尾のneedleは未確認です。

### Prefix Cache

従来の16K測定では、同じプロンプトを送っても YASAKANI の TTFT は初回・再送ともに3.10秒でした。
Qwen4 の実装は、エンジンに残っている状態と次の入力を照合し、完全一致や末尾への追記を再利用します。
入力が途中で分岐した場合もネイティブの切り戻しを試み、失敗すれば全入力を計算し直します。
再利用の確認には、レスポンスの `usage.prompt_tokens_details.cached_tokens` と
`timings.prompt_n` を使用します。

`--prefix-cache-mb` はホスト RAM 上の会話メタデータ索引の上限です。
索引のヒット数と、実際に再利用したトークン数は別の指標です。
`--conv-cache-mib` は [YASAKANI の FAQ](https://github.com/yasakani-dev/yasakani/blob/e900f938f14ed6f05bd0f1eaee261067ce31b26a/docs/FAQ.md)
で Qwen3.8 専用とされています。Qwen4 の実装は
[qwen4_native.py](https://github.com/yasakani-dev/yasakani/blob/e900f938f14ed6f05bd0f1eaee261067ce31b26a/python/yasakani/qwen4_native.py#L1146)
を参照してください。

共通の4K予備測定（各3試行）では、初回・同一入力の再送ともに TTFT の中央値は1.335秒で、
再送時の再利用は0トークンでした。直前の発言と回答を履歴に含めた2ターン目では
4,110〜4,112トークンを再利用し、TTFT の中央値は0.023秒でした。
測定条件と他バックエンドの結果は
[@docs/report/20261207-three-backend-baseline-smoke.html](../report/20261207-three-backend-baseline-smoke.html) に掲載しています。

### モデルと取得元

| 項目 | 値 |
|---|---|
| HF revision |  20fc66ac7e7f2a760b62c8a837edfb13153d0ada  |
| YASAKANI source |  e900f938f14ed6f05bd0f1eaee261067ce31b26a （v0.6.6） |
| Speed-Light 12GB v2 SHA-256 |  8d33638bed9f7afe27557faa03d733d72260704ad09f397a8a831ddd3266ad26  |
| PLE4 SHA-256 |  76763c3b4f09ed2e1a29b4dfd83221a006fb7a747baf6da3dc489096ff9802a8  |
| DFlash2 Q8 SHA-256 |  6acd12a6eb3d4b8c1d3c7dbec9fc54d99647d47348d2be569670193b85e94c89  |
| Vision Q8 SHA-256 |  参照:  SHA256SUMS.txt  |

Quality 16GB v2 は取得済みです。RTX 5060 Ti 16GB では 32K コンテキストまで動作し、64K は DFlash2 を無効にしても cudaMalloc で失敗しました。数学・コーディング12問の正答率は Speed-Light と同じ 100% で、速度は1.5〜1.8倍遅いです。通常運用は Speed-Light を既定とし、 yasakani.json  の files.weights で固定しています。24GB/32GB版は取得していません。

### 排他制御の実測（Phase 1）

| ケース | 結果 |
|---|---|
| LM Studio推論中 → YASAKANI | PASS（YASAKANI待機、LM完了後に切替） |
| YASAKANI推論中 → LM Studio | PASS（LM待機、YASAKANI完了後に切替） |
| DRAINING / FIFO | PASS（resident の draining=true、後続LMはYASAKANIの後） |
| 複数Agent同時要求 | PASS（3件のYASAKANI要求が完了、常駐は最大1） |
| キャンセル | PASS（Cancelled、リース解放） |
| 例外 | PASS（接続失敗後、リース解放） |
| 高優先度GPU計算 | PASS（Preempted、計算終了後に復旧） |
| 孤立プロセス回帰 | PASS（adopt → 後続要求で解放） |

LM Studio は gpu-rm の cgroup 外で起動しないと、gpu-rm 再起動時にアプリごと停止します。
現在はユーザーセッションの app scope で起動し、gpu-rm 再起動後もモデルを再ロードできます。

再試験中に、GPU0 の空きが約12.5GBまで減った状態で LM Studio の再ロードが
  unable to allocate CUDA0 buffer  で失敗しました。これは排他制御の失敗ではなく、
既存の2GPU分割とデスクトップ使用量に対するVRAM余裕の問題です。
LM Studio が正常にロードできていた時点の各ケースは上表のとおり PASS しています。

### 孤立プロセスの復旧

LM Studio API と  lms ps  が未ロードを返す一方、  llama-server  が約27 GiBを保持する状態を再現しました。
GPU RM はAPIの論理状態だけでなく、  ~/.lmstudio/  配下の  llama-server  プロセスを検出し、adopted lease として扱います。
後続バックエンドの要求時にのみ停止・VRAM解放を行い、管理対象外のプロセスは終了しません。
実際に孤立プロセスを検出し、YASAKANIへの切替時に解放できました。

### プロキシとOpenCode

- LM Studio プロキシ:  http://127.0.0.1:1240/v1
- YASAKANI プロキシ:  http://127.0.0.1:8766/v1
- バックエンド内部: LM Studio 1234、YASAKANI 8790
- OpenCode には  lmstudio/qwen4-35b-a3b  と  yasakani/qwen4-yasakani  を登録済みです。
- YASAKANI の variant は off / low / high / xhigh、context 524288、output 8192 です。

YASAKANI は Linux で  allow_reuse_address=False  のため、停止直後の再起動が EADDRINUSE で失敗していました。
 scripts/yasakani_serve.py  でこのソケットオプションだけをLinux向けに変更し、エンジンとモデルは変更していません。
