# ベンチマークと環境検証

## 品質・性能ベンチマーク

    local-llm benchmark --quick                 # 約 25–60 秒
    local-llm benchmark --suite coding
    local-llm benchmark --suite vision
    local-llm benchmark --suite math
    local-llm benchmark --suite effort
    local-llm benchmark --suite parallel --detailed

結果は  benchmarks/results/  に JSON と Markdown で保存され、比較用に Git 管理します。
GPU ごとのピーク VRAM と、同一時刻の合計ピークを別項目で記録します。
16K–256K の Prefill 速度も記録します。

生成コードのベンチマークは bubblewrap（bwrap 0.9.0）で実行します。 /usr  を読み取り専用で
bind し、 --unshare-all  でネットワーク・PID・IPC 等を分離し、一時 directory だけを書き込み可能に
します。実行は  /usr/bin/python3 -I  です。結果には  sandbox=bwrap  を記録します。

## 推論ループ

検出器の説明と指標の定義は [@docs/agents/reasoning_efficiency.md](reasoning_efficiency.md) を参照します。

    local-llm benchmark --suite reasoning-detector
    local-llm benchmark --suite reasoning-detector --trace trace.json
    local-llm benchmark --suite reasoning-efficiency --backend lmstudio --effort high
    local-llm benchmark --suite reasoning-efficiency --backend yasakani --effort high
    local-llm benchmark --suite reasoning-efficiency --backend all --quick
    local-llm benchmark --suite reasoning-efficiency --backend all --sweep sampling
    local-llm benchmark --suite reasoning-efficiency --backend all --sweep instructions
    local-llm ask --backend yasakani --effort off "質問"
    local-llm ask --backend lmstudio --effort high "質問"

結果は  benchmarks/results/reasoning/YYYYMMDD/  に保存します。バックエンド定義は
 configs/local-llm.toml  を正本とし、GPU Resource Manager のリースを経由します。
外部エージェントは 1240（LM Studio）または 8766（YASAKANI）の受付プロキシへ接続します。
バックエンドの 1234 / 8790 は管理・診断用です。

合成データによる検出器評価は小規模であり、実ログへの一般化を示しません。
  reasoning-agent  は sandbox の Agent 実行部が未実装のため、現状は明示的にエラーを返します。

## 環境検証

    scripts/verify_environment.py       # autostart・API・GPU RM・JIT・TTL・退避（再起動しない）
    scripts/verify_mixed_parallel.py    # OpenCode 2 件 + CLI 2 件の同時実行
    scripts/verify_reasoning_policy.py  # 指示追加の適用ログを確認

 scripts/verify_environment.py  は次を確認します。

1. LM Studio の autostart entry
2. LM Studio API の応答
3. GPU Resource Manager が 2 GPU を認識していること
4. JIT ロードの成功
5. idle TTL が 3600 秒で、 lms ps  が  / 1h  を表示すること
6. GPU 計算による退避と、計算終了後の復旧

実 PC の再起動をまたぐ確認は未実施です。[@docs/issues/1206_reboot_verification.md](../issues/1206_reboot_verification.md)

## テスト

    PYTHONPATH=src python3 -m pytest -q tests

変更後は  local-llm benchmark --quick  で品質と速度の退行を確認します。
