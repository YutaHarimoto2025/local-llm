# 直接 API と CLI

OpenCode 以外の Agent と人間が、LM Studio の Qwen4 を直接利用するための入口です。
実装は  src/local_llm/  にあります。

## CLI

任意の directory から実行できます。PATH は  ~/.local/bin/local-llm  です。

    local-llm status
    local-llm ask "この関数の計算量を説明して"
    local-llm ask --effort off "このJSONを整形して"
    local-llm ask --effort high --file input.py "問題点を列挙して"
    local-llm ask --image screenshot.png "エラーメッセージを抽出して"
    local-llm batch tasks.json --parallel 4
    local-llm benchmark --quick

    cat notes.txt | local-llm ask --effort off "3行で要約して"

-  --effort  は  off  と  high  のみ。 low / xhigh  は LM Studio が無視します。
-  --json  で回答と統計（トークン数、TTFT、速度）を分離します。
- 標準入力、画像、ファイル入力に対応します。

## Python API

    from local_llm import LocalLLMClient

    client = LocalLLMClient()
    result = client.ask("Explain this Python function.", effort="high")
    print(result.text, result.tokens_per_second)

    results = client.ask_many(
        ["Summarize document A.", "Extract data from B.", "Draft tests for C.", "Classify D."],
        max_parallel=4,
        effort="off",
    )

- 構造化出力は  response_format={"type": "json_schema", ...}  を渡します。 json_object  は 400 になります。
-  ask_many  はタスクごとに成功・例外を返し、1 件の失敗で他を失いません。
-  ResourceUnavailable / ResourceBusy / Preempted / BackendError  を区別できます。

## 既定値

 configs/local-llm.toml  が既定値の正本です。環境変数  LOCAL_LLM_*  が優先されます。

| 項目 | 既定値 |
|---|---|
| base_url |  http://127.0.0.1:1234/v1  |
| model |  qwen4-35b-a3b  |
| default_effort |  high  |
| max_parallel | 4 |
| request_timeout | 600 秒 |
| max_output_tokens | 8192 |
| require_gpu_manager | true |

## リース

直接 API はリクエストごとに GPU Resource Manager の共有リースを取得します。
GPU 計算中は待機し、タイムアウト時は  ResourceBusy  を返します。
これにより Qwen4 の再ロードが GPU 計算と重なることを防ぎます。
動作の詳細は [@docs/agents/gpu_rm.md](gpu_rm.md) を参照してください。
