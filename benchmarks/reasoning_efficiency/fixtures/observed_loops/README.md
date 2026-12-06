# observed_loops

  observed_vram_reconstructed.json  は、仕様書セクション2に書かれた症状から再構成したトレースである。
実際の Qwen4 の出力原文ではない。VRAM 計算の反復、確定済み結論の再検討、要求の再解釈、終了遅延を含むように作った。

実ログを入手したら、このファイルを置き換えるか別名で追加し、  provenance  に取得元と匿名化の有無を記す。
再構成ログに対する検出結果を、実環境のループ発生率として報告しない。

## 実ログ（2026-12-06）

  real_g6eCAq8OgJFg.json  と  real_24aVlDh1hZb3.json  は、OpenCode のセッションDBから
 scripts/export_opencode_trace.py  で書き出した評価用コピーです。

- 元データは変更していない。
- ホームパスと認証情報は匿名化した。
- ツール結果は SHA-256 に置き換えた。
- 推論本文と順序は保持した。
- 注釈は  annotations/real_logs.json  にあり、 partial: true  として recall のみを評価する。

対象は VRAM 配分、GPU 分散の追加確認、宣伝動画、promotion_movie、OpenCode 人気モデルです。
全候補を網羅したラベルではないため、注釈外の検出を precision の分母にしない。
