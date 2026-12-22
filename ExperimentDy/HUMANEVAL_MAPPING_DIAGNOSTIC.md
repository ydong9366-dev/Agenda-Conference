# HumanEval Mapping Comparison (2026-09-22)

## Setup

Both runs used the custom 80-task test split, qwen-plus, no memory,
one round, max-agents 5, batch-size 4, and llm-concurrency 4.
Checkpoint: `models/vgae/humaneval/graph_policy_qwenplus_train81.pth`.

Baseline log: `logs/qwen-plus_humaneval_agent_selection_2026-09-22_17-58-40.txt`.
Mapped log: `logs/qwen-plus_humaneval_agent_selection_2026-09-22_18-18-41.txt`.
Traces: `result/topology_traces/20260922.jsonl`, domain `humaneval`,
phase `eval_agent_selection`; isolate each run by its log timestamps.

Mapping: `clip((p - 0.490) / (0.509 - 0.490), 0, 1)`.
Score threshold 0.5 means raw cutoff 0.4995, versus baseline 0.5.
Recorded positive probabilities span 0.495893985 to 0.509640634.
Zeros include unrecorded masked/cycle-blocked directions, not just probabilities.
These are normalized scores, not calibrated probabilities.

## Results

| Metric | Baseline | Mapped |
| --- | ---: | ---: |
| Passed | 68/80 | 69/80 |
| Pass rate | 85.00% | 86.25% |
| Tasks with a communication edge | 64 | 68 |
| Total executed edges | 64 | 68 |
| Prompt tokens | 127322 | 127076 |
| Completion tokens | 43543 | 42734 |
| Logged cost | 0.1889436 | 0.1871288 |
| Evaluation seconds | 338.870 | 291.423 |
| Failed tasks (execution pipeline) | 0 | 0 |

Pair tasks by prompt and compare directed role edges, ignoring random node IDs.
Eight tasks changed topology: all eight retained their pass/fail outcome
(6 passed in each run). The other 72 tasks went from 62 to 63 passes:
four failures became passes and three passes became failures.
Thus the net gain occurred entirely on unchanged topologies. This single
comparison does not demonstrate a causal accuracy benefit from mapping.
Latency and token differences also include generation variability.

## Reproduction

```powershell
python -m ExperimentDy.run_humaneval_agent_selection --selection-model-dir models/agent_selection/score_mlp_3way --capability-model models/agent_selection/capability_humaneval.pkl --dataset-path datasets/humaneval/test.jsonl --load-model models/vgae/humaneval/graph_policy_qwenplus_train81.pth --optimized-spatial --edge-score-range 0.490 0.509 --density-threshold 0.5 --limit-questions 80 --batch-size 4 --llm-concurrency 4 --max-agents 5 --num-rounds 1 --decision-method FinalWriteCode --evaluation-timeout 5 --llm-name qwen-plus --memory-scope none
```

Retain the default cutoff for the primary result absent independent evidence
favoring mapping. Report this as a sensitivity comparison, not an untouched
test-set improvement: this test set was used to choose the mapping range.
