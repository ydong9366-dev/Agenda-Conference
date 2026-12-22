# HumanEval Training

## Data Requirements

The repository currently contains `datasets/humaneval/humaneval-py.jsonl`, a
161-task converted evaluation set, not the complete 164-task official benchmark.
The fixed custom split uses 81 training tasks in `datasets/humaneval/train.jsonl`
and 80 test tasks in `datasets/humaneval/test.jsonl`, shuffled with seed 42.
The original file is preserved. `datasets/humaneval/split_81_80_seed42.json`
records the source hash, output hashes, task IDs and source indices.
Reproduce it with `python -m ExperimentDy.prepare_humaneval_split`.
Identical reruns are accepted; conflicting existing files are not overwritten.

Provide a separate training JSONL using `--dataset-path`. Each row must include
`prompt`, `entry_point`, and `test` (Python tests defining `check(candidate)`).
Include `task_id` or `name` for traceability. A held-out file can be selected with
`--eval-dataset-path`; the default is the existing 161-task evaluation file.
The trainer rejects duplicate tasks, invalid tests, and training/evaluation overlap
by normalized task IDs or prompts before constructing models. This detects exact
normalized overlap, not all semantically equivalent rewrites.

If splitting the existing file into disjoint subsets, explicitly supply the
held-out subset and report results as a custom split, not the full benchmark.
Train-only and held-out data must be fixed before tuning.
For this split, training must use `--dataset-path datasets/humaneval/train.jsonl`
and `--eval-dataset-path datasets/humaneval/test.jsonl`. Evaluation must use
`--dataset-path datasets/humaneval/test.jsonl --limit-questions 80`.
Do not use the default complete source file as the held-out file: it overlaps
the training subset. Do not tune parameters on the 80 final test tasks.

With `--train-limit 81 --batch-size 4 --num-iterations 21`, the trainer visits
all 81 training tasks once; the final batch contains one task. Use a new filename
such as `models/vgae/humaneval/graph_policy_qwenplus_train81.pth` for its checkpoint.

## Training and Evaluation

`ExperimentDy.train_humaneval_vgae` defaults to `--graph-samples 2`,
`--memory-scope none`, `--num-rounds 1`, and `--decision-method FinalWriteCode`.
It uses the existing shared VGAE graph-policy trainer. Correctness comes from
executing the task's tests; graph reward includes the configured edge-density cost.
Hidden tests are used for reward, not supplied to agents as task input. Internal
feedback uses only examples in the public prompt.

Start with a small execution check on independent training data before a paid
full run. Keep the LLM, agent-selection settings, and memory schema consistent
between training and evaluation. Explicitly pass `--num-rounds 1` to the evaluation
entrypoint, whose older default remains two rounds. Use `--optimized-spatial`
to evaluate the learned graph. Use `--load-model=` for a fresh PowerShell run.

Checkpoints now include the training data fingerprint and task IDs. Resume rejects
changed tasks, tests, or ordering, and older checkpoints without this identity.
Evaluation rejects tasks overlapping the saved training subset and checkpoints
without verifiable training identity.

## Evaluation Edge Scores

The evaluation entrypoint accepts `--edge-score-range LOW HIGH` together with
`--optimized-spatial`. It uses `clip((p - LOW) / (HIGH - LOW), 0, 1)` as an
edge score. `--density-threshold` defaults to 0.5; the equivalent raw cutoff is
`LOW + threshold * (HIGH - LOW)`. Graph masks and cycle prevention still apply.
Without a range, evaluation uses the original probability threshold.

For example, `--edge-score-range 0.490 0.509 --density-threshold 0.5` selects
eligible edges at raw probability 0.4995. This is a sensitivity experiment,
not probability calibration or a model improvement. Traces retain original
probabilities and record mapped scores and the effective cutoff. Zero entries
can represent masked or cycle-blocked directions, not predicted probabilities.
Do not treat a test set used to choose this range as an untouched final test set.

## Execution Checks

Scoring restores top-level imports from a parseable task prompt without running
the function stub. Python response blocks are combined in order so imports and
helpers survive extraction. Multiple definitions of the entry function across
blocks are rejected rather than selecting among alternative answers.
Evaluation traces store `raw_answer`, `extracted_code`, `evaluation_error`,
`task_id`, and `evaluation_timeout` under `extra`. These fields support offline
failure diagnosis; older traces without these fields cannot be reconstructed.

Internal tests and reward tests execute in fresh Python subprocesses with timeouts.
Passing requires normal completion, not just exit status zero. Early exits,
failed assertions, syntax errors, and timeouts fail. Candidate definitions cannot
leak into the next candidate; empty internal test lists are marked unverified.
The legacy thread timeout helper is no longer used by the HumanEval execution path.
Process separation is not an operating-system security sandbox for hostile code.

Local verification (no paid API calls):

```powershell
python -m unittest tests.test_humaneval_training_safety tests.test_gsm8k_humaneval_training tests.test_graph_policy_training tests.test_vgae_training_logic tests.test_evaluate_mmlu
```
