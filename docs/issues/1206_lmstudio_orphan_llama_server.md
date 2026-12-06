# LM Studio 再起動後に llama-server が VRAM を保持する

- 状態: 回避策あり
- 起票: 2026-12-06

## 症状

LM Studio が再起動したあと、 lms ps  が「No models are currently loaded」でも
 nvidia-smi  上では llama-server が VRAM を保持し続ける。その状態では GPU Resource Manager が
空き VRAM 不足と判断し、すべてのリクエストが  ResourceBusy  になる。

2026-12-06 の実測では、GPU0 11,716 MiB / GPU1 15,436 MiB を孤児プロセスが保持していた。

## 原因

LM Studio の再起動時に、旧インスタンスの llama-server が親を失って残ることがある。
アプリ側の後始末が完了していない。

## 回避策

    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
    kill -9 <llama-server の pid>
    systemctl --user restart gpu-rm

## 対応案

- 再起動を検知して孤児 llama-server を終了する手順を  scripts/  に追加する。
-  verify_environment.py  は GPU 計算ジョブを回収するよう修正済み。孤児検出は未実装。

## 参照

- 現行仕様: [@docs/agents/gpu_rm.md](../agents/gpu_rm.md)
- 検証: [@docs/agents/benchmark.md](../agents/benchmark.md)
