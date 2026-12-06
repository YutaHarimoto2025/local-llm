# 文書管理

## 配置

 docs/  は役割で分けます。

| directory | 内容 | 正本か |
|---|---|---|
|  docs/agents/  | 実装・運用上の確定事項 | 正本 |
|  docs/humans/  | 人間向けの要点（HTML）。詳細は agents へリンク | 要点 |
|  docs/report/  | ベンチマークの HTML 報告。入口は  index.html  | 測定記録 |
|  docs/open/  | 将来入れたい機能の構想・設計案 | 正本でない |
|  docs/issues/  | 後回しにした事項と、直近で対処する課題 | 正本でない |
|  docs/archive/  | 完了した課題と旧版の記録 | 参照用 |

- 着手予定と担当が決まっているものは  docs/issues/ 、決まっていない構想は  docs/open/  に置きます。
-  docs/agents/  は内容別の subdirectory に分類し、リポジトリ全体の概要と横断規約だけを直下に残します。
- 同じ分類の文書が 1 件だけなら、原則として category directory を作らず直下に置きます。
- 人間向けの要点は  docs/humans/index.html  にまとめ、詳細な値・条件・例外は  docs/agents/  を参照させます。

## 正本の更新

- ソースコードや設定を変更した場合、確定仕様に影響するときは同じ変更内で対応する  docs/agents/  を更新します。
- 正本には現時点で有効な確定事項だけを書きます。撤回済みの案や修正の経緯は本文に残さず、現行の規則へ置き換えます。
- 同じ概念の詳細は 1 つの正本に置き、ほかの文書はリンクと要約だけにします。
- LM Studio のライブ設定はアプリが管理します。リポジトリには  configs/lmstudio/  のスナップショットを置き、
  変更したら同じ変更内で更新します。

## 課題の完了

-  docs/issues/  の対処が完了したら、確定した仕様を  docs/agents/  へ反映します。
- 完了した文書は「対応日」と「反映先」を追記して  docs/archive/  へ移します。
- 一部だけ実装した場合は、実装済みを正本へ移し、未実装分を新しい  docs/issues/  文書へ切り分けます。

## ファイル名

-  docs/open/  と  docs/issues/ :  MMDD_<topic>.md （作成月日）。
-  docs/archive/ :  YYYYMM_<topic>.md （記録の時期）。
-  docs/agents/ : 内容が分かる英小文字の名前。連番は使わない。

## 文書間の参照

リポジトリ内の文書を指すときは、表示名を  @docs/...  にし、リンク先は書いたファイルからの
相対パスにします。

- Markdown:  [@docs/agents/project.md](project.md) （ docs/agents/  から書く場合）
- HTML:  <a href="../agents/project.md">@docs/agents/project.md</a> （ docs/humans/  から書く場合）

参照先が存在しない文書はリンクにせず、通常の文章で書きます。
