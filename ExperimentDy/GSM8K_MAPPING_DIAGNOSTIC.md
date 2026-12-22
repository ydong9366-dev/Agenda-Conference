# GSM8K Mapping Diagnostic (2026-09-22)

## Observed Baseline

Source: `logs/qwen-plus_gsm8k_agent_selection_2026-09-22_13-08-04.txt`.
Trace: `../result/topology_traces/20260922.jsonl`, GSM8K evaluation records
between 13:08:04 and 13:13:53 local time (20 records).

- Accuracy: 20/20; reported failed tasks: 0.
- Selected teams: 18 two-agent teams, 2 single-agent teams.
- Actual inter-agent edges: 0 (final aggregation still executes).
- Runtime: 339.775 seconds; reported cost: 0.0440672.
- Input/output tokens: 22,964 / 12,848.
- 36 recorded candidate-direction probabilities, excluding diagonal zeros:
  minimum 0.05829959; median 0.06118138; maximum 0.07073976.

## Offline Topology Replay

The saved probabilities were replayed through the actual
`Graph.construct_spatial_connection` method, with the original role order,
FullConnected candidate masks and cycle checks. No LLM calls were made.
These counts predict topologies only; mapped accuracy and cost are unknown.

The mapping is `score = clip((p - LOW) / (HIGH - LOW), 0, 1)`.
With a score threshold of 0.5, the raw threshold is `(LOW + HIGH) / 2`.
This is a fixed score transformation, not calibrated success probabilities.

| Range | Raw threshold | Tasks with edges / 20 | Total edges |
| --- | ---: | ---: | ---: |
| No mapping | 0.500 | 0 | 0 |
| 0.058, 0.062 | 0.060 | 11 | 11 |
| 0.058, 0.064 | 0.061 | 10 | 10 |
| 0.058, 0.066 | 0.062 | 5 | 5 |
| 0.058, 0.070 | 0.064 | 2 | 2 |

All replayed edges point from Math Solver to Mathematical Analyst. The two
directional probabilities are close; traversal order and cycle prevention also
affect this outcome. It does not establish that the model learned the best direction.

## Next Comparison

Try `--optimized-spatial --edge-score-range 0.058 0.066 --density-threshold 0.5`
on the same 20 questions, using the same checkpoint, qwen-plus, no memory,
batch size 1, and LLM concurrency 4. Compare accuracy, edges, total tokens and cost
against the baseline. The choice is a limited-connectivity diagnostic, not an
accuracy-optimized or validated threshold. No mapped API evaluation has been run.

Because these questions informed the mapping, treat them as tuning data. Freeze
the rule before final evaluation on the remaining 1,299 questions, using
`--eval-offset 20 --limit-questions 1299`. Keep the unmapped baseline for comparison;
do not infer communication benefits from the appearance of edges alone.
