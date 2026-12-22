# Same-Task Graph Policy Training

## Paper and Adaptation

The supplied *Beyond Serial Bottlenecks* PDF, Section 3.3.2 (page 5) and
Appendix C (page 11, equations 10-13), trains graph generation with task
utility and a graph policy gradient. Appendix C uses 20 graph samples and
does not require single-edge ablation labels. It does not specify our
leave-one-out baseline, density cost, or KL coefficient.

Agenda already had a graph policy term. This option changes the comparison
from one rollout against a global EMA to multiple independent rollouts of
the **same task**, with the same selected agents, scores, and initial memory.
The suggested two samples reduce cost relative to the paper, but increase
estimator variance. They are not guaranteed to be cheaper than every legacy
local-replay run or to provide different answers.

AgentSelection, node/pair memory features, the attention-based variational
encoder, directed decoder, and DAG cycle checks remain unchanged. This is
an adaptation of the training objective, not an exact architecture reproduction.

## Objective and Safeguards

For each sampled graph k:

```text
R_k = correctness_k - edge_cost_weight * |E_k| / max(n*(n-1)/2, 1)
A_k = R_k - mean(R_j for j != k)
L = -mean(stop_gradient(A_k) * log P_k) + kl_weight * KL
    + sparsity_weight * mean_allowed_edge_probability
```

`log P_k` includes accepted and rejected eligible Bernoulli decisions;
cycle-blocked edges are not independent decisions. Latents are sampled
through reparameterization. Existing exploration, when enabled, is included
in the sampling likelihood. The command below uses no extra epsilon bias.

- `--graph-samples 1` preserves legacy training. Values >=2 enable graph
  policy mode and ignore edge replay, communication BCE, and EMA settings.
- No diversity rejection or reward-seeking retries are used. Tied rewards
  give zero policy gradient; KL/sparsity may still update the model.
- Single-agent tasks execute once and have no topology loss.
- A failed rollout invalidates the entire group. No group memory is committed.
- Memory updates happen only after a valid group, from sample zero regardless
  of correctness. Other samples never write memory. Summarization costs remain.
- This mode supports one spatial round only. It is not a causal edge labeler
  or a separate reward model, and full rollouts can differ due to LLM noise.

## First Run

From the repository root in PowerShell, run 20 training tasks, up to 40 graph
executions, and 5 optimizer iterations. Disable the extra sparsity loss to
avoid applying two separate density pressures during this diagnostic.

```powershell
python -m ExperimentDy.train_mmlupro_vgae `
  --selection-model-dir models/agent_selection/score_mlp_3way `
  --load-model= `
  --save-model models/vgae/mmlupro/graph_policy_smoke20.pth `
  --train-limit 20 --num-iterations 5 --batch-size 4 `
  --graph-samples 2 --max-agents 3 --num-rounds 1 `
  --llm-name qwen-plus --llm-temperature 0 --lr 0.0001 `
  --training-edge-epsilon 0 --training-edge-epsilon-final 0 `
  --kl-loss-weight 0.00002 --sparsity-loss-weight 0 `
  --edge-cost-weight 0.01 --memory-scope none
```

Check `VGAE GRAPH SUMMARY`: `accuracy_contrast_groups`, `tie_groups`,
`mean_distinct_graphs`, and `mean_abs_advantage`. These are per-iteration
counts/statistics. `accuracy` averages valid rollouts, not best-of-M answers
or validation performance. `communication=0` is expected in this mode.
Traces use phase `train_vgae_graph_policy` and include each candidate.

If contrasts are absent, distinguish identical graphs, equal correctness,
and cost-only differences before scaling up. More separated probabilities
or more edges are not proof of useful communication. Test the saved model
on a fixed validation subset using the existing evaluation entry point,
matching the checkpoint's memory schema and selector settings. Evaluation
still uses posterior-mean probabilities and its threshold (initially 0.5);
it does not use answer keys to choose a graph. Training-to-evaluation
transfer must be measured, not assumed.

Do not resume an old edge-supervision optimizer into this objective. Start
with `--load-model=`. Subsequent resumes must retain graph sample count,
dataset membership/order, and feature schema. Changing `train-limit` is
not a supported exact resume. Keep previous checkpoints for comparison.

## GSM8K and HumanEval

`train_gsm8k_vgae` and `train_humaneval_vgae` accept the same graph-policy,
exploration, KL, sparsity, edge-cost, and temperature options. Explicitly set
`--graph-samples 2 --num-rounds 1` for graph-policy training; the sample-count
default remains 1 for legacy compatibility. HumanEval now defaults to one round.

Both trainers require `--dataset-path` pointing to a training-only JSONL.
The previous defaults reused the evaluation file. This requirement does not
automatically split data or detect overlap: verify that training and evaluation
question/task IDs are disjoint before any paid run. Use the official GSM8K
training split; the local 1,319-row file must not be assumed to be training data.
HumanEval has no official training split: use separate code-training tasks or
publish a fixed custom partition, and do not report trained-on tasks as held-out
HumanEval performance. No dataset files are created or downloaded by this change.

GSM8K grading normalizes signed numbers, decimals, and thousands separators;
missing numeric answers remain incorrect rather than becoming zero. It retains
the final-number extraction convention required by the prompts. HumanEval
supports official tests that only define `check` as well as the local converted
tests that invoke `test_check`. Its subprocess timeout is not a security sandbox:
run generated code in an isolated, credential-free environment.

## Dataset-Isolated Memory

Persistent memory is read and written under `Memory/<domain>/`, where domain
is `mmlu`, `mmlupro`, `gsm8k`, or `humaneval`. The `global` layout stores all
roles in `intrinsic_memory.json`; `role_files` uses `roles/<role>.json`.
Both IMemory and CMemory stay within the dataset directory. Directories are
created on the first save. Legacy shared files under `Memory/` are not migrated
or read automatically because their dataset provenance may be mixed.

`--memory-scope none` still disables memory; `session` keeps memory in the
process and training checkpoint, not these persistent files. Existing checkpoint
memory is still restored by the domain/schema-checked loader; this path change
does not clean or reclassify memory already embedded in old checkpoints.
