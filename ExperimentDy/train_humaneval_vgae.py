"""Train the HumanEval VGAE with AgentSelection and official test execution."""

from __future__ import annotations

import argparse
import asyncio
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from AgentSelection.dataset_config import build_agent_specs
from ExperimentDy.agent_selection_adapter import MMLUAgentSelector
from ExperimentDy.humaneval_dataset import DEFAULT_EVAL_PATH, HumanEvalExperimentDataset
from ExperimentDy.train_mmlu_vgae import Tee, _load_checkpoint, train_vgae
from PrePrune.graph.vgae_graph import Graph
from PrePrune.llm.model_names import DEFAULT_MODEL_NAME
from PrePrune.utils.const import GDesigner_ROOT
from ExperimentDy.topology import get_kwargs

# Register the shared agent implementation and HumanEval prompt set.
import PrePrune.agents.analyze_agent  # noqa: F401,E402
import PrePrune.llm.gpt_chat  # noqa: F401,E402
import PrePrune.prompt.humaneval_prompt_set  # noqa: F401,E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Iterative HumanEval VGAE training with AgentSelection."
    )
    parser.add_argument("--selection-model-dir", required=True)
    parser.add_argument("--dataset-path", required=True,
                        help="Training-only JSONL; do not reuse held-out evaluation tasks.")
    parser.add_argument("--eval-dataset-path", default=str(DEFAULT_EVAL_PATH),
                        help="Held-out JSONL checked for task overlap before training.")
    parser.add_argument("--capability-model", default=None)
    parser.add_argument("--max-agents", type=int, default=5)
    parser.add_argument("--f2-weight", type=float, default=0.5)
    parser.add_argument("--selection-budget", type=float, default=None)
    parser.add_argument("--selection-min-gain", type=float, default=0.03)
    parser.add_argument("--selection-target-utility", type=float, default=None)
    parser.add_argument(
        "--selection-device", default="auto", choices=["auto", "cpu", "cuda"]
    )
    parser.add_argument("--selection-concurrency", type=int, default=4)
    parser.add_argument("--mode", default="FullConnected")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--graph-samples", type=int, default=2,
                        help="1: legacy edge supervision; >=2: same-task graph policy.")
    parser.add_argument("--num-iterations", type=int, default=10)
    parser.add_argument("--num-rounds", type=int, default=1)
    parser.add_argument("--llm-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--decision-method", default="FinalWriteCode")
    parser.add_argument("--optimized-temporal", action="store_true")
    parser.add_argument("--load-model", default="")
    parser.add_argument("--save-model", default="models/vgae/humaneval/model.pth")
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--evaluation-timeout", type=float, default=5.0)
    parser.add_argument("--density-threshold", type=float, default=0.5)
    parser.add_argument("--training-edge-epsilon", type=float, default=0.10)
    parser.add_argument("--training-edge-epsilon-final", type=float, default=0.01)
    parser.add_argument("--kl-loss-weight", type=float, default=2e-5)
    parser.add_argument("--sparsity-loss-weight", type=float, default=0.0)
    parser.add_argument("--edge-cost-weight", type=float, default=0.01)
    parser.add_argument("--llm-temperature", type=float, default=0.0)
    parser.add_argument("--reward-baseline-decay", type=float, default=0.9)
    parser.add_argument("--ablation-top-k", type=int, default=1)
    parser.add_argument(
        "--ablation-interval",
        type=int,
        default=1,
        help="Run edge ablation every N iterations; 0 disables ablation.",
    )
    parser.add_argument("--communication-loss-weight", type=float, default=0.25)
    parser.add_argument("--communication-blend", type=float, default=0.1)
    parser.add_argument(
        "--memory-scope",
        default="none",
        choices=["none", "session", "persistent"],
    )
    parser.add_argument(
        "--memory-layout", default="global", choices=["global", "role_files"]
    )
    parser.add_argument("--memory-race-probe", action="store_true")
    parser.add_argument("--detect-state-race", action="store_true")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    if args.graph_samples < 1:
        raise ValueError("graph-samples must be positive")
    if args.graph_samples > 1 and (args.num_rounds != 1 or args.optimized_temporal):
        raise ValueError("Graph policy mode currently requires one spatial round")
    if args.num_rounds < 1:
        raise ValueError("num-rounds must be positive")
    if args.graph_samples == 1 and args.ablation_interval > 0 and args.ablation_top_k > 0:
        if args.num_rounds != 1 or args.optimized_temporal:
            raise ValueError("Local edge interventions require one spatial round")
    if args.train_limit is not None and args.train_limit < 1:
        raise ValueError("train-limit must be positive")
    if not 0 <= args.training_edge_epsilon_final <= args.training_edge_epsilon < 1:
        raise ValueError("Expected 0 <= final epsilon <= initial epsilon < 1")
    if not 0 <= args.reward_baseline_decay < 1:
        raise ValueError("reward-baseline-decay must be in [0, 1)")
    if not 0 <= args.communication_blend < 1:
        raise ValueError("communication-blend must be in [0, 1)")
    if not 0 <= args.llm_temperature <= 2:
        raise ValueError("llm-temperature must be in [0, 2]")
    if any(value < 0 for value in (args.kl_loss_weight, args.sparsity_loss_weight,
                                   args.edge_cost_weight, args.communication_loss_weight)):
        raise ValueError("Loss and edge cost weights must be non-negative")
    if args.num_iterations < 1 or args.batch_size < 1:
        raise ValueError("num-iterations and batch-size must be positive")
    if args.ablation_interval < 0 or args.evaluation_timeout <= 0:
        raise ValueError("ablation-interval must be non-negative and timeout positive")

    dataset_train = HumanEvalExperimentDataset(
        args.dataset_path, evaluation_timeout=args.evaluation_timeout,
    )
    dataset_train.assert_disjoint(HumanEvalExperimentDataset(args.eval_dataset_path))
    if args.train_limit is not None:
        dataset_train = dataset_train.subset(limit=args.train_limit)
    if not len(dataset_train):
        raise ValueError("Training dataset is empty")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / datetime.now().strftime(
        f"{args.llm_name}_humaneval_vgae_training_%Y-%m-%d_%H-%M-%S.txt"
    )
    log_file = log_path.open("w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = sys.stdout

    _, agent_specs = build_agent_specs("humaneval")
    selector = MMLUAgentSelector(
        model_dir=args.selection_model_dir,
        max_agents=args.max_agents,
        device=args.selection_device,
        capability_model=args.capability_model,
        f2_weight=args.f2_weight,
        budget=args.selection_budget,
        min_gain=args.selection_min_gain,
        target_utility=args.selection_target_utility,
        max_concurrency=args.selection_concurrency,
        dataset="humaneval",
    )

    agent_names = ["AnalyzeAgent"] * len(agent_specs)
    kwargs = get_kwargs(args.mode, len(agent_names))
    kwargs["node_kwargs"] = [{"role": agent.name} for agent in agent_specs]
    graph = Graph(
        domain="humaneval",
        llm_name=args.llm_name,
        agent_names=agent_names,
        decision_method=args.decision_method,
        optimized_spatial=True,
        optimized_temporal=args.optimized_temporal,
        memory_scope=args.memory_scope,
        memory_layout=args.memory_layout,
        memory_race_probe=args.memory_race_probe,
        detect_state_race=args.detect_state_race,
        **kwargs,
    )

    resume_state = _load_checkpoint(graph, args.load_model)
    if resume_state is not None:
        identity = (resume_state.get("task_sampler") or {}).get("dataset_identity")
        if identity != dataset_train.dataset_identity():
            raise RuntimeError("Checkpoint HumanEval training data identity missing or changed")
    save_path = Path(args.save_model)
    if not save_path.is_absolute():
        save_path = Path(GDesigner_ROOT) / save_path

    print("[ExperimentDy] Iterative AgentSelection -> HumanEval VGAE training")
    print(f"[ExperimentDy] selection model: {args.selection_model_dir}")
    print(f"[ExperimentDy] llm model: {args.llm_name}")
    print(f"[ExperimentDy] batch size: {args.batch_size}")
    print(f"[ExperimentDy] training questions: {len(dataset_train)}")
    print(f"[ExperimentDy] optimizer steps: {args.num_iterations}")
    print(f"[ExperimentDy] memory scope: {args.memory_scope}")
    print(f"[ExperimentDy] training dataset: {dataset_train.path}")
    print(f"[ExperimentDy] graph samples: {args.graph_samples}")
    if args.graph_samples > 1:
        print("[ExperimentDy] Same-task graph policy; edge replay and communication BCE disabled")
    print(f"[ExperimentDy] checkpoint: {save_path}")
    print(f"[ExperimentDy] log: {log_path}")

    await train_vgae(
        graph,
        dataset_train,
        selector,
        iterations=args.num_iterations,
        batch_size=args.batch_size,
        num_rounds=args.num_rounds,
        lr=args.lr,
        save_path=save_path,
        density_threshold=args.density_threshold,
        ablation_top_k=args.ablation_top_k,
        communication_loss_weight=args.communication_loss_weight,
        communication_blend=args.communication_blend,
        ablation_interval=args.ablation_interval,
        domain="humaneval",
        resume_state=resume_state,
        graph_samples=args.graph_samples,
        training_edge_epsilon=args.training_edge_epsilon,
        training_edge_epsilon_final=args.training_edge_epsilon_final,
        kl_loss_weight=args.kl_loss_weight,
        sparsity_loss_weight=args.sparsity_loss_weight,
        edge_cost_weight=args.edge_cost_weight,
        llm_temperature=args.llm_temperature,
        reward_baseline_decay=args.reward_baseline_decay,
    )


if __name__ == "__main__":
    asyncio.run(main())
