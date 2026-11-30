# Failure distribution (F1-F6)

Counts and percentage of failed trials. Uses final_code where set, otherwise the first-pass proposal.
Extra and duplicate records are coded under F5, together with missing, partial, and wrong-stage mutations.

| Model | Failed | F1 | F2 | F3 | F4 | F5 | F6 | Reviewed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen 3.5 9B | 15 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (6.7%) | 14 (93.3%) | 0 (0.0%) | 0/15 |
| GPT-OSS 20B | 28 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 16 (57.1%) | 12 (42.9%) | 0 (0.0%) | 4/28 |
| DeepSeek chat | 28 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 28 (100.0%) | 0 (0.0%) | 0/28 |
| Qwen 3.5 4B | 21 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 21 (100.0%) | 0 (0.0%) | 0/21 |
| Phi-4-mini 3.8B | 80 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 80 (100.0%) | 0/80 |
| **All models** | **172** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 17 (9.9%) | 75 (43.6%) | 80 (46.5%) | 4/172 |

Worksheet: `failure_distribution/failures_to_code.csv`. Set `final_code` to F1-F6 and rerun with `--review-csv`.
