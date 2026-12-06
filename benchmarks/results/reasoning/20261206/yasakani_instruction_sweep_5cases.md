# yasakani_instruction_sweep

| condition | accuracy | loop_rate | mean_seconds | p95_seconds | mean_reasoning_tokens | mean_redundant_token_ratio | mean_multilingual_mixing_rate | mean_japanese_naturalness_proxy | system_suffix_tokens |
|---|---|---|---|---|---|---|---|---|---|
| none | 0.8 | 0.36 | 2.47 | 9.73 | 290.4 | 0.016 | 0.88 | 0.08 | {'chars': 0, 'words': 0} |
| anti-loop | 0.8 | 0.36 | 2.37 | 9.73 | 308.0 | 0.021 | 0.84 | 0.118 | {'chars': 591, 'words': 78} |
| japanese | 0.84 | 0.24 | 2.38 | 9.73 | 273.1 | 0.026 | 0.321 | 0.59 | {'chars': 218, 'words': 6} |
| both | 0.8 | 0.36 | 2.83 | 9.9 | 299.0 | 0.031 | 0.333 | 0.581 | {'chars': 774, 'words': 81} |
