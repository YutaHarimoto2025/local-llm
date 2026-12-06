# reasoning_efficiency

推論ループ検出器の回帰データと、実モデルの reasoning-efficiency ケースを置く。

## ディレクトリ

| パス | 内容 |
|---|---|
|  cases.json  | 実モデルに投げる単一リクエストのケース |
|  fixtures/synthetic_loops/  | L01–L10 の合成異常ログ |
|  fixtures/productive_reasoning/  | 正常な長時間推論 6 件 |
|  fixtures/observed_loops/  | 症状記述から再構成したログ（原文ではない） |
|  annotations/  | 異常区間の注釈 |

## 注釈形式

  start_text  は注釈区間の開始文字列、  occurrence  は何番目の出現か（1 始まり）。
  end_text  を省略すると  start_text  の長さを区間とする。  end_text  は開始位置より後で最初に一致した箇所の末尾までを区間とする。
  types  は同じ区間に付与できる分類の集合である。検出器は複数分類を同時に返してよい。

    [
      {
        "fixture": "synthetic_loops/l01_exact_repeat.json",
        "normal": false,
        "loops": [
          {"types": ["sentence", "paragraph", "lexical"],
           "start_text": "...", "occurrence": 2}
        ]
      }
    ]

  normal: true  のトレースは異常区間を持たず、検出が 1 件でもあれば偽陽性として数える。

## 実ログの追加

1. 元の  reasoning  と  answer  を順序どおりに保存する。個人情報・認証情報・非公開パスを匿名化する。
2. 異常を強調する編集をしない。編集した場合は  provenance  に明記する。
3. 異常区間を  annotations/  に追加する。判定根拠が曖昧な区間は  types  を絞る。
4. 閾値調整用と最終評価用を分ける。同じトレースで調整と評価を繰り返さない。

現在の合成データは検出器の実装確認用であり、性能の一般化を示すものではない。
