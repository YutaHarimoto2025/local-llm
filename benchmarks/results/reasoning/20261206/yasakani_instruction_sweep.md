# yasakani_instruction_sweep

| condition | accuracy | loop_rate | mean_seconds | p95_seconds | mean_reasoning_tokens | mean_redundant_token_ratio | mean_multilingual_mixing_rate | mean_japanese_naturalness_proxy | system_suffix_tokens |
|---|---|---|---|---|---|---|---|---|---|
| none | 1.0 | 0.167 | 1.56 | 2.89 | 159 | 0.008 | 1.0 | 0.0 | {'chars': 0, 'words': 0} |
| anti-loop | 1.0 | 0.167 | 1.39 | 2.77 | 136.7 | 0.03 | 1.0 | 0.1 | {'chars': 591, 'words': 78} |
| japanese | 1.0 | 0.167 | 1.3 | 2.69 | 111.7 | 0.008 | 0.475 | 0.671 | {'chars': 218, 'words': 6} |
| both | 1.0 | 0.333 | 1.48 | 2.58 | 141.7 | 0.023 | 0.409 | 0.701 | {'chars': 774, 'words': 81} |
