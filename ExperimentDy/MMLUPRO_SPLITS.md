# MMLU-Pro Custom Split

This is a custom evaluation protocol, not the official full-test benchmark.
The official 70-question validation set remains development-only because it
has already been used for debugging and AgentSelection score collection.

Run `python -m ExperimentDy.mmlupro_splits` once to create the manifest.
The command refuses to overwrite an existing manifest. It samples the official
test CSV using seed 42, with 25 training, 10 validation, and 100 test questions
per category (350 / 140 / 1400 across 14 categories).
Questions identified in existing MMLU-Pro topology traces and the latest
evaluation dataset dump are excluded from all three sets. This audit cannot
identify historical runs whose records were deleted or stored elsewhere.

The manifest freezes IDs, exclusions, and a source-data hash. Checkpoints bind
to its hash; resuming training additionally checks the ordered training IDs.
Old smoke checkpoints cannot resume on this new protocol. Use session memory
to start with an empty memory bank; evaluation loads training memory and does
not update it. Keep the same manifest for all comparison experiments.

## Commands

Run from the repository root. No LLM calls occur during split generation.

```powershell
python -m ExperimentDy.mmlupro_splits

python -m ExperimentDy.train_mmlupro_vgae --selection-model-dir models/agent_selection/score_mlp_3way --save-model models/vgae/mmlupro/custom350_session.pth --num-iterations 88 --batch-size 4 --num-rounds 1 --ablation-top-k 1 --ablation-interval 4 --memory-scope session --memory-layout global --llm-name qwen3-8b

python -m ExperimentDy.run_mmlupro_agent_selection --selection-model-dir models/agent_selection/score_mlp_3way --load-model models/vgae/mmlupro/custom350_session.pth --split validation --limit-questions 140 --batch-size 1 --memory-scope session --density-threshold 0.5 --llm-name qwen3-8b
```

88 iterations cover one pass over 350 questions; the final batch contains two
questions. Single-agent tasks do not provide topology optimization updates.
This is a starting budget, not a guarantee of convergence. Calibrate on the
validation split, then freeze settings and evaluate with `--split test
--limit-questions 1400`. Do not tune against final-test results.
