# yasakani_agent

{
 "meta": {
  "backend": "yasakani",
  "model": "qwen4-yasakani",
  "effort": "off"
 },
 "result": {
  "backend": "yasakani",
  "model": "qwen4-yasakani",
  "variant": "off",
  "session_id": "ses_db51b596affedGfepsIn20Nsf4",
  "ok": true,
  "ratio_ok": true,
  "tests_ok": true,
  "timed_out": false,
  "seconds": 11.53,
  "stdout_tail": "ool-calls\",\"snapshot\":\"22bbe5abb87309e02f8279112dde8e1ed5bfcc51\",\"cost\":0,\"tokens\":{\"input\":38,\"output\":49,\"reasoning\":0,\"cache\":{\"read\":17886,\"write\":0}}}}\n{\"type\":\"step_start\",\"timestamp\":1796552839445,\"sessionID\":\"ses_db51b596affedGfepsIn20Nsf4\",\"part\":{\"id\":\"prt_24ae4d115001X74BnAbV5lRAdq\",\"sessionID\":\"ses_db51b596affedGfepsIn20Nsf4\",\"messageID\":\"msg_24ae4cffa001BI2yE2hLDxczbc\",\"type\":\"step-start\",\"snapshot\":\"22bbe5abb87309e02f8279112dde8e1ed5bfcc51\"}}\n{\"type\":\"text\",\"timestamp\":1796552839643,\"sessionID\":\"ses_db51b596affedGfepsIn20Nsf4\",\"part\":{\"id\":\"prt_24ae4d1170010kEGGs3ex3yVyV\",\"sessionID\":\"ses_db51b596affedGfepsIn20Nsf4\",\"messageID\":\"msg_24ae4cffa001BI2yE2hLDxczbc\",\"type\":\"text\",\"text\":\"変更とテストを実行しました。\\n\\n**変更内容:**\\n- configs/model.toml の ratio を \\\"0.38/0.62\\\" から \\\"0.40/0.60\\\" に変更しました\\n\\n**テスト結果:**\\n```\\n.                                                                        [100%]\\n1 passed in 0.00s\\n```\\n\\nテストは正常に通過しました。\",\"time\":{\"start\":1796552839447,\"end\":1796552839643}}}\n",
  "stderr_tail": "",
  "test_output": ".                                                                        [100%]\n1 passed in 0.00s\n",
  "answer": "変更とテストを実行しました。\n\n**変更内容:**\n- configs/model.toml の ratio を \"0.38/0.62\" から \"0.40/0.60\" に変更しました\n\n**テスト結果:**\n```\n.                                                                        [100%]\n1 passed in 0.00s\n```\n\nテストは正常に通過しました。",
  "reasoning_chars": 0,
  "report": {
   "backend": "yasakani",
   "model": "qwen4-yasakani",
   "effort": "off",
   "trace_id": "ses_db51b596affedGfepsIn20Nsf4",
   "reasoning_tokens": null,
   "answer_tokens": null,
   "elapsed_seconds": null,
   "loop_detected": false,
   "loop_score": 0.0,
   "loop_types": [],
   "loop_onset_token": null,
   "tokens_after_loop_onset": null,
   "estimated_redundant_tokens": 0,
   "estimated_redundant_token_ratio": 0.0,
   "lexical_repetition": {
    "3gram": 0.0,
    "5gram": 0.0,
    "8gram": 0.0,
    "16gram": 0.0
   },
   "window_repetition": {
    "256": {
     "max": 0.0,
     "last": 0.0
    },
    "512": {
     "max": 0.0,
     "last": 0.0
    },
    "1024": {
     "max": 0.0,
     "last": 0.0
    },
    "2048": {
     "max": 0.0,
     "last": 0.0
    }
   },
   "unique_token_ratio": 0.0,
   "repetition_trend": 0.0,
   "longest_repeat": null,
   "semantic_evaluator": "tfidf-word",
   "semantic_repetition_rate": 0.0,
   "semantic_novelty": 1.0,
   "repeated_claims": [],
   "repeated_calculations": [],
   "repeated_tool_calls": [],
   "termination_attempts": 0,
   "task_success": null,
   "finish_reason": "stop",
   "tokenizer": "word",
   "total_tokens": 0,
   "progress_events": 0,
   "tokens_since_last_progress": 0,
   "stalls": [],
   "findings": [],
   "turn_metrics": [
    {
     "turn": 0,
     "reasoning_word_tokens": 0,
     "answer_word_tokens": 62,
     "findings": 0,
     "loop_types": [],
     "elapsed_seconds": null,
     "compaction": false,
     "reasoning_tokens": null,
     "prompt_tokens": null
    }
   ]
  }
 }
}
