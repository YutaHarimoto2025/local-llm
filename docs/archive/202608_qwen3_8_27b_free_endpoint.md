# Qwen3.8-27B Free Community Endpoint

> アーカイブ: 2026-12-06 に docs/archive/ へ移しました。現行仕様は [@docs/agents/qwen4.md](../agents/qwen4.md) を参照してください。

Hugging Face Space:

https://huggingface.co/spaces/victor/Qwen3.8-27B-free-endpoint

## 概要

`victor/Qwen3.8-27B-free-endpoint` は、Qwen公式の `Qwen/Qwen3.8-27B` を Hugging Face 上の NVIDIA H200 で公開している、無料の Community Endpoint です。

ローカルでモデルをロードせず、OpenAI互換API経由で Qwen3.8-27B を利用できます。

これは Qwen公式が運営するAPIではなく、Hugging Faceユーザー `victor` が公開している共有エンドポイントです。

## 主な特徴

| 項目 | 内容 |
|---|---|
| Model | `Qwen/Qwen3.8-27B` |
| 精度 | BF16、無量子化 |
| パラメータ | 27B dense |
| Attention | Hybrid Attention |
| Context | 262,144 tokens native |
| 入力 | Text + Image |
| 画像 | 最大4枚 / request |
| Video | 無効 |
| Tool calling | 対応 |
| Streaming | 対応 |
| Reasoning | 対応 |
| API | OpenAI-compatible Chat Completions |
| Engine | vLLM |
| GPU | NVIDIA H200 141 GB ×1、負荷時最大2台 |
| API key | 不要 |
| 料金 | 無料 |
| Rate limit | 約30 requests/min/IP |

## ローカルQ4版との違い

現在ローカルで利用している

```text
Qwen3.8-27B-Q4_K_M.gguf
```

は4bit級に量子化したモデルです。

一方、このCommunity Endpointは

```text
Qwen3.8-27B BF16
```

をH200上で動かしています。

したがって、このEndpointは量子化による性能劣化がないため、ローカルQ4版との比較基準として利用できます。

```text
Local
Qwen3.8-27B Q4_K_M
    ↓
RTX 4080 16 GB
    ↓
低VRAM・オフライン
ただし量子化による精度低下あり

Community Endpoint
Qwen3.8-27B BF16
    ↓
NVIDIA H200 141 GB
    ↓
モデル本来に近い性能
ただし外部サービス
```

## 推論性能

公開Endpoint側の実測値:

```text
First token: 約0.7秒
Decode: 約110 tokens/s / stream（idle時）
```

MTP（Multi-Token Prediction）による speculative decoding が有効化されています。

この値はモデルそのもののベンチマーク性能ではなく、この特定Deploymentの推論速度です。

## Reasoning

Thinkingはデフォルトで有効です。

`reasoning_effort` で推論量を調整できます。

```text
none
low
medium
xhigh
```

OpenAI形式の `high` も受け付け、近いレベルへマッピングされます。

デフォルトは共有サーバーの負荷を抑えるため `medium` です。

Thinking時の推奨sampling:

```text
temperature = 1.0
top_p       = 0.95
top_k       = 20
```

Thinkingなし:

```text
temperature      = 0.7
top_p            = 0.80
top_k            = 20
presence_penalty = 1.5
```

## API

Base URL:

```text
https://g9hnto0u7lvbu837.us-east-2.aws.endpoints.huggingface.cloud/v1
```

Model ID:

```text
Qwen/Qwen3.8-27B
```

API keyは不要です。

OpenAI互換クライアントがAPI key文字列を要求する場合は、

```text
none
```

など任意の文字列を指定できます。

### curl

```bash
curl https://g9hnto0u7lvbu837.us-east-2.aws.endpoints.huggingface.cloud/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3.8-27B",
    "messages": [
      {
        "role": "user",
        "content": "Explain a KV cache."
      }
    ]
  }'
```

## OpenCodeで利用する場合

OpenAI-compatible providerとして登録できます。

例:

```json
{
  "provider": {
    "hf-qwen38": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Qwen3.8-27B HF BF16",
      "options": {
        "baseURL": "https://g9hnto0u7lvbu837.us-east-2.aws.endpoints.huggingface.cloud/v1",
        "apiKey": "none"
      },
      "models": {
        "Qwen/Qwen3.8-27B": {
          "name": "Qwen3.8-27B BF16 (HF)"
        }
      }
    }
  }
}
```

OpenCode上のモデル指定:

```text
hf-qwen38/Qwen/Qwen3.8-27B
```

## 適した用途

- Qwen3.8-27Bそのものの性能確認
- ローカルQ4_K_M版との品質比較
- OpenCodeとの互換性確認
- Tool calling / Agent性能の試験
- 262k contextの試験
- 画像入力を含む試験
- ローカルGPUのVRAM制約を受けずにQwenを評価する

## 注意点

### Community Endpoint

Qwen公式運営ではありません。

公開者は Hugging Faceユーザー `victor` です。

### 機密情報を送らない

外部サーバーへリクエストを送信するため、以下は送信しない運用が安全です。

- 社内コード
- 非公開リポジトリ
- API key
- `.env`
- 個人情報
- 未公開資料

機密データを扱う場合はローカルQwenを利用します。

### Rate limit

約30 requests/min/IPです。

超過すると:

```text
HTTP 429
Retry-After
```

が返ります。

Agentが並列tool callを大量に行う場合は制限に到達する可能性があります。

### 恒久サービスではない

公開者は、この無料Endpointをローンチ後の一定期間で終了する予定と明記しています。

したがって、本番環境や恒久的な依存先としては利用しません。

## 位置づけ

このEndpointの主な価値は、

```text
Qwen3.8-27B BF16 の基準性能
```

を無料で確認できることです。

ローカルQ4版と同じタスクを実行して比較すると、

```text
モデル能力そのもの
    vs
量子化・VRAM制約による性能低下
```

を切り分けやすくなります。

## 参考

- Community Endpoint  
  https://huggingface.co/spaces/victor/Qwen3.8-27B-free-endpoint
- Qwen3.8-27B official model  
  https://huggingface.co/Qwen/Qwen3.8-27B
