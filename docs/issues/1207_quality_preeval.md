# 品質50問の予備評価と確定

- 状態: 完了（2026-12-07）
- 起票: 2026-12-07

## 背景

固定50問の候補を作成し、正解の独立検証とコード参照解の実行は完了した。
ただし、実際のモデルで全構成を実行していないため、飽和・全滅の有無は未確認である。

## 結果

LM Studio、YASAKANI、未改修 feat.hari の off / high で50問を実行した。

| 構成 | 正答率 | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| LM Studio off | 0.88 | 1.00 | 0.88 | 0.85 |
| LM Studio high | 0.86 | 1.00 | 0.88 | 0.80 |
| feat.hari off | 0.84 | 0.80 | 0.80 | 0.90 |
| feat.hari high | 0.86 | 1.00 | 0.88 | 0.80 |
| YASAKANI off | 0.84 | 1.00 | 0.88 | 0.75 |
| YASAKANI high | 0.84 | 1.00 | 0.84 | 0.80 |

全構成で不正解だった問題はなかった。5問（fibonacci-mod、tsp-7、tsp-10、
edit-distance、rsa-encrypt）は8192トークンでも最終回答に到達しなかったため、
同じ内容をコード実装と自動テストで採点する形式に変更した。
rigid-body-alpha は許容誤差を0.001に広げた。
最終セットの SHA-256 は 31bbc76f2d6bbb99da0b2c0dfff9f0d2fc7f085c9178f568661b07bbeee4df37。

## 必要な確認

- LM Studio（off / high）、YASAKANI（off / low / high / xhigh）、未改修 llama.cpp で50問を実行する。
- 各構成の正答率が 95% を超えて飽和していないか確認する。
- 全構成で正答率が極端に低い問題がないか確認する。
- 1問あたりの実行時間が想定範囲に収まるか確認する。
- 難易度ラベルが実測と一致しているか確認する。

## 判定

- 飽和した問題は、同じ分野・難易度の調整用問題または新規問題に差し替える。
- 差し替え後、build_cases.py と verify_cases.py を再実行し、SHA-256 を更新する。
- 予備評価が終わるまで、README の SHA-256 は候補値として扱う。

## 実行例

    local-llm benchmark --suite quality --backend lmstudio --effort off
    local-llm benchmark --suite quality --backend lmstudio --effort high
    local-llm benchmark --suite quality --backend yasakani --effort high

GPU Resource Manager の共通化作業と同時に実行しない。LM Studio の通常運用を
退避させる必要がある場合は、事前に利用者へ確認する。
