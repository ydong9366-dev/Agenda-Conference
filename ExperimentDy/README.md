# ExperimentDy

This experiment connects `AgentSelection.selector` to the existing MMLU VGAE
training and evaluation flow.

The runtime pipeline is:

```text
task -> AgentSelection MLP -> selected roles and scores -> VGAE topology -> execution
```

The selector model must already exist, for example:

```powershell
python -m AgentSelection.score_mlp.train `
  --input result/agent_selection/compatibility_scores_raw.jsonl `
  --output-dir models/agent_selection/score_mlp_all `
  --epochs 80 `
  --device cpu
```

Run a training smoke test:

```powershell
python -m ExperimentDy.run_mmlu_agent_selection `
  --selection-model-dir models/agent_selection/score_mlp_all `
  --optimized-spatial `
  --train-only `
  --batch-size 2 `
  --num-iterations 1
```

Run evaluation with a saved VGAE checkpoint:

```powershell
python -m ExperimentDy.run_mmlu_agent_selection `
  --selection-model-dir models/agent_selection/score_mlp_all `
  --load-model models/vgae/model.pth `
  --limit-questions 10 `
  --batch-size 2
```

Use `--memory-scope session` or `--memory-scope persistent` when validating
IMemory and CMemory features. The matching capability model is loaded
automatically; pass `--f2-weight 0` to disable capability coverage.

## Evaluation Concurrency

All four `run_*_agent_selection` entrypoints accept `--batch-size` (concurrent
questions) and `--llm-concurrency` (concurrent agent and decision calls across
that evaluation; default 4). Start with `--batch-size 2 --llm-concurrency 4`.
Each question uses an isolated graph and a read-only memory snapshot.
Nodes start as soon as all their predecessors finish; unrelated slow nodes
do not block them. The decision node still waits for every selected agent.
Paths that write memory retain layer barriers. Cancelling a synchronous call
keeps its concurrency slot until the worker exits.

Compare elapsed time and answers on the same questions and fixed topology
settings before increasing concurrency. Current per-question Token/cost
traces use differences of global counters and can include overlapping tasks;
use `--batch-size 1` when collecting per-question usage comparisons.

## Iterative VGAE Training

Use `train_mmlu_vgae.py` for multi-step VGAE training. In this entrypoint,
`--num-iterations` is the number of optimizer updates, and each update uses
`--batch-size` tasks. The default starts from a fresh VGAE and uses session
memory:

```powershell
python -m ExperimentDy.train_mmlu_vgae `
  --selection-model-dir models/agent_selection/score_mlp_3way `
  --load-model= `
  --num-iterations 10 `
  --batch-size 4 `
  --memory-scope session
```

The latest checkpoint is saved to `models/vgae/model.pth` after every
iteration. It contains VGAE and optimizer state, the reward baseline, sampler
position, feature schema, and role memories. Use
`--load-model models/vgae/model.pth` to resume compatible training.

Checkpoints created before schema version 2 are intentionally rejected. Start
the revised trainer with `--load-model=` and write a new checkpoint. Training
uses deterministic LLM calls, performs one top-edge ablation per iteration,
and keeps ablation memory read-only. Evaluation restores the training memory
from the checkpoint without updating it; pass the same `--memory-scope` used
for training.

## Agent Selection Objective

The default selector keeps the highest-compatibility role, then adds another
role only when it provides enough marginal capability coverage. The default
coverage weight is `0.5`, and the matching
`models/agent_selection/capability_*.pkl` file is loaded automatically.
`--f2-weight 0` disables coverage; because lower-scoring roles then have no
incremental relevance, the selector normally stops after the anchor role.
`--selection-target-utility` is retained for backward-compatible experiments
but is not used by default.
