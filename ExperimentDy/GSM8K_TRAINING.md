# GSM8K Training

## Data

Run commands from the repository root with the Agenda311 environment activated.
Use `datasets/gsm8k/train.jsonl` (7,473 official training records) for training and
`datasets/gsm8k/gsm8k.jsonl` (1,319 records) for held-out evaluation. The files
were checked for normalized-question overlap: zero matches.

Training data source: https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/train.jsonl

Download URL: https://cdn.jsdelivr.net/gh/openai/grade-school-math@master/grade_school_math/data/train.jsonl

SHA256: `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465`.

The trainer checks the entire supplied training file against `--eval-dataset-path`
before constructing models. Checkpoints record the selected questions, answers,
and order; resuming with changed training data is rejected. Evaluation also checks
its questions against the checkpoint's training subset. Old GSM8K checkpoints
without dataset identity cannot verify isolation and are rejected by evaluation.
MMLU and MMLU-Pro checkpoint handling is unchanged.

## No-Memory Training

This command uses the first 300 official training records for one pass (75 batches
of four). It is an initial training budget, not a claim of sufficient convergence.
For an initial execution check, use `--train-limit 4 --num-iterations 1` and a
different checkpoint filename. Start the 300-question run with `--load-model=`;
do not resume a four-question checkpoint against a different dataset subset.

```powershell
python -m ExperimentDy.train_gsm8k_vgae `
  --selection-model-dir models/agent_selection/score_mlp_3way `
  --capability-model models/agent_selection/capability_gsm8k.pkl `
  --dataset-path datasets/gsm8k/train.jsonl `
  --eval-dataset-path datasets/gsm8k/gsm8k.jsonl `
  --load-model= `
  --save-model models/vgae/gsm8k/graph_policy_qwenplus_train300.pth `
  --train-limit 300 `
  --num-iterations 75 `
  --batch-size 4 `
  --graph-samples 2 `
  --max-agents 4 `
  --num-rounds 1 `
  --llm-name qwen-plus `
  --llm-temperature 0 `
  --lr 0.0001 `
  --training-edge-epsilon 0 `
  --training-edge-epsilon-final 0 `
  --kl-loss-weight 0.00002 `
  --sparsity-loss-weight 0 `
  --edge-cost-weight 0.01 `
  --memory-scope none
```

`--graph-samples 2` compares two sampled graphs for the same task and selected
agents, using correctness minus communication density cost as reward. It disables
legacy edge-ablation supervision. Single-agent tasks execute once and provide no
topology gradient. Zero epsilon disables extra uniform exploration, not VGAE or
Bernoulli sampling. Batch size controls gradient accumulation, not concurrent
task execution. Memory is neither read nor updated with `--memory-scope none`.

## Checks and Limitations

Inspect logs in `ExperimentDy/logs/` for invalid calls, distinct sampled graphs,
accuracy contrast groups, token cost, and saved checkpoints. Passing software
tests does not establish learned communication gains; evaluate against single-agent
and no-communication baselines on held-out data.

The decision few-shot example that repeated a held-out question was replaced.
Historical `result/agent_selection/gsm8k_train_test.jsonl` contains two unique
questions marked as training that overlap local evaluation. This does not prove
the current selector was trained on them; audit selector provenance before claiming
the entire pipeline has no evaluation contamination.
