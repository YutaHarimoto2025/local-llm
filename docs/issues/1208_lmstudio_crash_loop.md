# LM Studio クラッシュループ

- 状態: 修正済み（2026-12-08）
- 起票: 2026-12-08

## 症状

再起動後に負荷が高く、LM Studio が約20秒ごとに SIGSEGV で落ちていた。
coredump の Control Group は gpu-rm.service で、/tmp/.mount_LM-* が起動のたびに
変わっていた。GPU0 はデスクトップ用途だけで約3.3 GiB、モデルは未ロードだった。

## 原因

LmStudioAdapter.loaded_models() が REST API の失敗時に lms ps へフォールバックしていた。
lms ps は LM Studio が未起動だと LM Studio 自体を起動する。GPU RM の supervisor が
毎秒 loaded() を呼ぶため、起動→SIGSEGV→lms ps→再起動のループになっていた。
起動時の gpu-rm は GNOME セッションより先に動くため、LM Studio が描画環境なしで
起動されていたこともクラッシュの要因とみられる。

## 修正

loaded_models() は REST API のみを使い、API が応答しない場合は空集合を返す。
VRAM を保持した孤立プロセスは orphaned() の /proc 走査で検出する。
lms ps は起動副作用があるため、監視経路から呼ばない。

## 復旧手順

    systemctl --user stop gpu-rm
    pkill -f '/tmp/.mount_LM-'
    pkill -f 'LM-Studio-0.4.30-2-x64.AppImage'
    # グラフィカルセッションから LM Studio を起動
    ~/Applications/LM-Studio-0.4.30-2-x64.AppImage --no-sandbox &
    systemctl --user start gpu-rm

## 確認

修正後は負荷平均が 15 前後から 3.6 へ低下し、新しい coredump は発生していない。
LM Studio 起動後の推論リクエストも成功した。
