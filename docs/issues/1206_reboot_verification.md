# 実 PC 再起動をまたぐ環境検証

- 状態: 未実施
- 起票: 2026-12-06

## 目的

autostart、LM Studio API、GPU Resource Manager、JIT ロード、TTL、GPU 計算による退避が、
実 PC の再起動後にも成立することを確認する。

## 現状

 scripts/verify_environment.py  は再起動を行わない。各項目は起動済みの環境で 6/6 PASS しているが、
再起動をまたぐ確認は未実施。

## 手順

1. PC を再起動する。
2. ログイン後、LM Studio の autostart と API が立ち上がることを確認する。
3.  PYTHONPATH=src python3 scripts/verify_environment.py  を実行する。
4. 6/6 PASS を確認し、結果を作業記録に残す。

## 完了条件

- 再起動後に 6/6 PASS。
- 失敗した項目は  docs/issues/  に切り分ける。

## 参照

- 検証手順: [@docs/agents/benchmark.md](../agents/benchmark.md)
- 現行仕様: [@docs/agents/qwen4.md](../agents/qwen4.md)
