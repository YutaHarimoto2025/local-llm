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
    local-llm ask --backend yasakani --effort high "この設定を確認して"
    local-llm ask --backend original --effort high "この設定を確認して"
    local-llm ask --instructions both "この関数を日本語で説明して"
    local-llm benchmark --quick

    cat notes.txt | local-llm ask --effort off "3行で要約して"

- LM Studio と feat.hari のエフォートは off / high、YASAKANI のエフォートは off / low / high です。
  YASAKANI の low と high には同じサンプリング設定を使います。
-  --json  で回答と統計（トークン数、TTFT、速度）を分離します。
-  --backend  で  configs/local-llm.toml  のバックエンドを選びます。既定は  lmstudio  です。
-  --instructions  は  none / anti-loop / japanese / both  を選び、  configs/prompts/  の指示をシステムプロンプトへ追記します。既存の  --system  は置換しません。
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
- 同じ指示文は  local_llm.instructions  から取得できます。

      from local_llm.instructions import InstructionSet, append_once
      system = append_once(base_system, InstructionSet.parse("both").suffix())
      result = client.ask(prompt, system=system)

  既存のシステムプロンプトに追記する場合は  append_once  を使います。マーカーがある場合は重複しません。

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
