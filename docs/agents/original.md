# feat.hari: 第三のローカル推論バックエンド

未改修の上流 llama.cpp を基盤にした独立バックエンドです。LM Studio と YASAKANI は
そのまま維持し、比較基準として扱います。

## 結論

2GPU 分散・384K・4並列で動作し、テキスト、画像、Tool Calling、ストリーミング、
キャンセル、Prefix Cache を確認しました。GPU Resource Manager の共通
LoadProfile と排他制御に統合済みです。現時点では投機的デコードと
Phase-aware Sampling を有効にしていません。

| 項目 | 値 |
|---|---|
| 内部バックエンド ID | original |
| OpenCode 表示名 | Qwen4-35B-A3B Q4_K_M llama.cpp (local) feat.hari |
| モデル ID | original/qwen4-35b-a3b |
| 直接 API | http://127.0.0.1:8791/v1 |
| 受付プロキシ | http://127.0.0.1:8767/v1 |
| GPU RM ジョブ | qwen4-original |
| 上流コミット | 5c28615b8266246ce5859320fad5ca622682e4aa |
| バイナリ | ~/.cache/feat-hari/llama-server-current（5c28615へsymlink） |
| 旧バイナリ | ~/opt/llama.cpp-feat-hari/build-feat-hari/bin/llama-server（845648f） |
| ビルド | scripts/build_llama_cpp_feat_hari.sh |

## 実行構成

| 項目 | 値 |
|---|---|
| モデル | Qwen4-35B-A3B-Q4_K_M.gguf（既存と共用） |
| Vision | mmproj-Qwen4-35B-A3B-BF16.gguf（CPU 配置） |
| Context | 393,216 |
| Parallel | 4 |
| KV | q4_0 / q4_0、unified |
| Flash Attention | on |
| GPU 分散 | layer、tensor-split 0.38 / 0.62 |
| Batch / Ubatch | 1024 / 256 |
| Reasoning | off / high（reasoning_effort をテンプレートへ渡す） |

Vision projector は CPU に置いています。GPU に置くと 384K/4 で GPU0 の
空きが足りず、下位プロファイルでも mtmd のロードが失敗したためです。
画像1枚あたり約1.8秒で処理でき、テキスト性能には影響しません。

## ロードプロファイル

2026-12-07 の実測です。need はモデル本体の GPU 別使用量（MiB）。
デスクトップ使用量は含めていません。

| プロファイル | Context | 並列 | GPU0 need | GPU1 need | 状態 |
|---|---:|---:|---:|---:|---|
| 384K/4 | 393,216 | 4 | 10,700 | 15,520 | 実測 |
| 384K/3 | 393,216 | 3 | 10,750 | 15,530 | 未実測・保守値 |
| 384K/2 | 393,216 | 2 | 10,800 | 15,540 | 未実測・保守値 |
| 320K/4 | 327,680 | 4 | 10,500 | 15,350 | 推定 |
| 288K/4 | 294,912 | 4 | 10,400 | 15,240 | 実測 |
| 256K/4 | 262,144 | 4 | 10,350 | 15,100 | 実測 |

GPU RM のジョブ予約は最小プロファイル（10,350 / 15,100）にしています。
これは、VRAM 圧迫時にも admission を通し、load 時に実際の空きに合う
最大プロファイルを選ぶためです。グループ qwen4 の排他制御により、
同じ GPU に別の LLM が同時常駐することはありません。

384K/4 の実測ピークは GPU0 14,322 MiB、GPU1 15,513 MiB（デスクトップ込み）。
GPU0 の余裕は約1.6 GiB、GPU1 は約0.3 GiB です。GPU RM の安全余裕は
GPU0 128 MiB、GPU1 64 MiB とし、デスクトップ使用量が増えると 320K/4 以下へ落ちます。700 MiB を外部から確保した状態では 256K/4 が選ばれ、
1,600 MiB では 288K/4 が選ばれることを確認しました。

## 確認済み機能

| 機能 | 結果 |
|---|---|
| モデルロード・アンロード | GPU RM 経由で成功。アンロード後に VRAM 解放を確認 |
| テキスト生成 | 成功 |
| 画像入力 | 成功（赤丸と青四角を認識） |
| Tool Calling | get_weather を city=Osaka で呼び出し |
| ストリーミング | 成功 |
| キャンセル | Cancelled で終了し、サーバーは継続 |
| Prefix Cache | 同一7.7Kプロンプトで wall 2.28s → 0.17s、cache_n=7,727 |
| 4並列 | 4リクエスト完了、集計 175.6 tok/s |
| 3バックエンド切替 | LM Studio → feat.hari → YASAKANI → LM Studio を確認 |
| 384K/4 | 成功。n_ctx=393,216、n_slots=4 |
| VRAM 圧迫時の縮小 | 256K/4、288K/4 へのフォールバックを確認 |

## 品質ベースライン

50問の固定セット、off / high の結果です。詳細は
docs/report/20261207-quality-baseline-v1.1.html。

| Effort | 正答率 | Easy | Medium | Hard | 平均秒 |
|---|---:|---:|---:|---:|---:|
| off | 0.86 | 0.80 | 0.80 | 0.95 | 8.7 |
| high | 0.88 | 1.00 | 0.88 | 0.85 | 13.7 |

LM Studio は off 0.90 / high 0.86、YASAKANI は off 0.82 / high 0.84 でした。
現段階では品質差は小さく、feat.hari の優位は主に速度と構成の自由度です。

## 運用手順

    local-llm ask --backend original "質問"
    local-llm benchmark --suite quality --backend original --effort high --runs 1
    systemctl --user status gpu-rm
    gpu-rm status
    systemctl --user status local-llm-proxy@original

ログは ~/.cache/feat-hari/llama-server-<profile>.log に保存します。
設定の正本は configs/local-llm.toml の [backends.original] と
configs/gpu-rm.toml の [jobs.qwen4-original] です。

## 上流更新（2026-12-08）

845648f から 5c28615 へ更新しました。旧ビルドは
~/opt/llama.cpp-feat-hari/build-feat-hari に残しています。新規ビルドは
~/opt/llama.cpp-next/build-feat-hari で、次のコマンドで再現できます。

    LLAMA_SRC=$HOME/opt/llama.cpp-next \
    LLAMA_COMMIT=5c28615b8266246ce5859320fad5ca622682e4aa \
    scripts/build_llama_cpp_feat_hari.sh

比較結果（384K/4、none、high）:

| 項目 | 845648f | 5c28615 |
|---|---:|---:|
| 固定50問 正答率（2回） | 0.94 / 0.92 | 0.92 / 0.96 |
| 平均秒（2回） | 12.61 / 11.02 | 10.80 / 11.01 |
| 1並列Decode | 98.4 tok/s | 101.0 |
| 2並列Decode | 156.7 tok/s | 161.9 |
| 4並列Decode | 224.3 tok/s | 229.8 |
| TTFT | 0.115 s | 0.119 s |
| 画像入力 | 成功 | 成功 |
| Tool Calling / キャンセル | 成功 | 成功 |
| 384K/4ロード | 成功 | 成功 |

品質は実行間のばらつきの範囲で、速度は約3%改善しました。新コミットを採用し、
ロールバックは ~/.cache/feat-hari/llama-server-current を旧バイナリへ向け直します。

## 投機的デコード初期評価

2026-12-07 に未改修の上流実装で ngram 系を比較しました。定型反復（同一文を100回）では
ngram-mod が 115 → 551 tok/s、ngram-map-k が 115 → 392 tok/s でした。
一方、散文とコードではどの方式も約115 tok/sで、ベースラインと変わりません。
ngram-simple は反復でも効果がありませんでした。

追加検証では、384K/4 で ngram-mod の TTFT、Prefix Cache、Agentタスク完了時間、
ピークVRAM、固定50問の品質を none と比較しました。TTFT 0.115→0.121秒、
Agentタスク平均 0.55→0.52秒、GPU0 peak +15 MiB、品質 0.94→0.94 で、
実質的な悪化はありません。2並列は 157→220 tok/s、4並列は 224→242 tok/s でした。
64K/128K の needle 回帰も両方正解しています。448K/1 はロードできましたが、
448K/4、512K/1、512K/4 は VRAM 不足で失敗しました。

異なるプロンプトの並列では、2並列が142.2→145.8 tok/s、4並列が212.1→197.7 tok/sで、
同一プロンプト依存の改善であることが分かりました。Agentタスクの完了時間にも明確な
改善がないため、ngram-mod の常時有効化は見送ります。評価記録は
docs/report/20261208-feat-hari-ngram-mod.html に保持します。

## 制約と未実施

- 固定ビルドに `draft-mtp` があり、手元の Q4_K_M の GGUF にも nextn の予測ヘッドが1層あります。
  384K・4並列でヘッドを読み込んでドラフトを採択できるかは未確認です。
- 手元の YASAKANI 用 DFlash2 ドラフトは .yskn 形式です。固定ビルドの
  [DFlash2 手順](https://github.com/ggml-org/llama.cpp/blob/845648f8a0a74c018feeb2209df046b16cb7522a/docs/speculative.md#dflash2-draft-dflash2)
  が要求する互換 GGUF ドラフトはローカルにありません。費用対効果は未測定です。
- 上流の ngram-mod は採択率25%未満が5回続くと共有のハッシュ表をリセットします。
  リクエストごとの処理時間を基準にドラフトを休止する挙動は、固定ビルドでは確認していません。
- MTP は有効にしていません。384K での KV 確保と Gated DeltaNet の
  再帰状態ロールバックを評価してから判断します。
- ngram-mod は none と比較済みです。DFlash2 と MTP は未評価です。
- Phase-aware Sampling は未実装です。
- 384K/3 と 384K/2 は実測していません。保守的な need 値を置いています。
- 384K/4 は GPU0 の余裕が小さいため、デスクトップの使用量によっては
  320K/4 以下へ落ちます。
- YASAKANI は量子化が異なるため、品質差はエンジン差と量子化差を分離できません。
