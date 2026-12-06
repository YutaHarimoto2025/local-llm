# 品質50問の予備評価と確定

- 状態: 未実施
- 起票: 2026-12-07

## 背景

固定50問の候補を作成し、正解の独立検証とコード参照解の実行は完了した。
ただし、実際のモデルで全構成を実行していないため、飽和・全滅の有無は未確認である。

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
