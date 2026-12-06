from __future__ import annotations

from local_llm.reasoning.live import language_metrics


def test_language_metrics_distinguish_japanese_and_english() -> None:
    jp = language_metrics("設定ファイルの比率を変更します。GPU0の空き容量を確認します。")
    en = language_metrics("Change the ratio in the config file and check free memory.")
    assert jp["japanese_char_ratio"] > 0.8
    assert jp["multilingual_mixing_rate"] < 0.2
    assert en["japanese_char_ratio"] == 0.0
    assert en["multilingual_mixing_rate"] == 1.0


def test_code_blocks_do_not_count_as_language_mix() -> None:
    text = "日本語の説明です。\n```python\nprint('hello')\n```\n以上です。"
    metrics = language_metrics(text)
    assert metrics["japanese_char_ratio"] > 0.8
