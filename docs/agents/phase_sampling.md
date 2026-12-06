# Phase別サンプリング（thinking / answer 分離）の実現性

対象: Qwen4-35B-A3B を動かす LM Studio と YASAKANI。SmallTide の phase-aware
sampling（思考は高温、回答は低温）を既存ランタイムで再現できるかを確認した。

## 結論

現行の LM Studio / YASAKANI OpenAI 互換 API では実現できない。両者とも
`temperature` を1リクエスト1値で受け取り、生成途中で切り替える口がない。
`thinking_temperature` を送っても HTTP 200 で受理されるが、値は使われない。
既定サンプリングの変更は行わず、設定項目も追加しない。追加しても no-op になるため。

## SmallTide の実装

参照: `/tmp/SmallTide/crates/smalltide-cli/src/qwen4_server.rs`

- サーバー内部のトークンループで、生成トークンごとに温度を選ぶ。
- `step_temp = if in_think { thinking_temperature } else { temperature }`
- `in_think` はトークンID列のパーサーが `<|im_start|>think` 系の境界を検出して更新する。
- リクエストは `thinking_temperature` を受け取る。つまりサンプリングは
  エンジン内部の状態機械であり、API のパラメータ切り替えではない。

したがって再現には、llama.cpp / LM Studio 側のサンプラー、またはストリームを
差し替えるプロキシで「思考トークン中だけ別温度」を実装する必要がある。
YASAKANI は自前のサーバーコードを持つため実装余地はあるが、エンジン変更に
あたる。LM Studio は外部バイナリであり、同じことはできない。

## 実測した API の挙動（2026-12-06）

同一プロンプトを `temperature=0.0` と `thinking_temperature=1.3` で繰り返した。

| バックエンド | 試行 | 思考テキスト |
|---|---|---|
| YASAKANI (8766) | 5 | 5回とも完全一致 |
| LM Studio (1240) | 3 | 3回とも完全一致 |

温度 0 の貪欲生成と同じ結果であり、`thinking_temperature` は無視されている。
HTTP 200 が返ることはサポートの証拠にならない。未知フィールドを捨てているだけである。

## 代替案

1. **リクエスト分割**: 思考だけ高温で生成し、回答を別リクエストで低温生成する。
   思考内容をプロンプトへ戻す必要があり、KV キャッシュを再利用できない。
   長文では prefill が二重になり、速度上の利点が消える。
2. **YASAKANI エンジン改造**: `in_think` 相当の状態をサンプラーへ渡す。
   実装量は小さいが、上流 API との互換性と保守の負担が増える。
3. **固定温度の比較のみ継続**: 既存の T1（0.85）などの比較を続ける。
   現時点の暫定候補は temperature 0.85 だが、既定値にはしない。

## DFlash2 / Hybrid Lookup への含意

投機的デコードは提案トークンの採否にサンプラーを使う。phase ごとに温度を
変えると、思考中と回答中で受理分布が変わる。SmallTide はこの組み合わせを
内部実装で扱うが、API 層で温度を差し替える方式では投機的デコードの設定と
整合しない。導入するならエンジン側で一体的に実装する必要がある。

## 未対応

- YASAKANI エンジンへの phase-aware サンプラー実装
- リクエスト分割方式の速度・品質測定
- DFlash2 / Hybrid Lookup との同時評価
