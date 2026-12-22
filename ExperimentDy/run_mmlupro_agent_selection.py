"""Run MMLU-Pro with AgentSelection connected to the VGAE pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from AgentSelection.dataset_config import build_agent_specs
from ExperimentDy.mmlupro_splits import DEFAULT_MANIFEST, load_split
from ExperimentDy.agent_selection_adapter import MMLUAgentSelector
from ExperimentDy.evaluate_mmlu import evaluate, _resolve_edge_threshold
from ExperimentDy.train_mmlu_vgae import Tee, _load_checkpoint
from PrePrune.graph.vgae_graph import Graph
from PrePrune.llm.model_names import DEFAULT_MODEL_NAME
from PrePrune.utils.const import GDesigner_ROOT
from ExperimentDy.topology import get_kwargs

# Register the shared agent implementation and MMLU-Pro prompt set.
import PrePrune.agents.analyze_agent  # noqa: F401,E402
import PrePrune.llm.gpt_chat  # noqa: F401,E402
import PrePrune.prompt.mmlupro_prompt_set  # noqa: F401,E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MMLU-Pro with AgentSelection and VGAE."
    )
    parser.add_argument("--selection-model-dir", required=True)
    parser.add_argument("--capability-model", default=None)
    parser.add_argument("--max-agents", type=int, default=6)
    parser.add_argument("--f2-weight", type=float, default=0.5)
    parser.add_argument("--selection-budget", type=float, default=None)
    parser.add_argument("--selection-min-gain", type=float, default=0.03)
    parser.add_argument("--selection-target-utility", type=float, default=None)
    parser.add_argument(
        "--selection-device", default="auto", choices=["auto", "cpu", "cuda"]
    )
    parser.add_argument("--selection-concurrency", type=int, default=4)
    parser.add_argument("--mode", default="FullConnected")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--llm-concurrency", type=int, default=4)
    parser.add_argument("--num-rounds", type=int, default=1)
    parser.add_argument("--llm-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--decision-method", default="FinalRefer")
    parser.add_argument("--optimized-spatial", action="store_true")
    parser.add_argument("--optimized-temporal", action="store_true")
    parser.add_argument("--load-model", default="")
    # Keep the structural decision threshold independent from checkpoint
    # diagnostics. Select it on a separate validation protocol and lock it
    # before reporting test results.
    parser.add_argument("--density-threshold", type=float, default=0.5)
    parser.add_argument(
        "--edge-score-range", type=float, nargs=2, metavar=("LOW", "HIGH"),
        default=None,
        help="Evaluation only: clip((p-LOW)/(HIGH-LOW), 0, 1) and threshold the score; preserves raw trace probabilities.",
    )
    parser.add_argument("--limit-questions", type=int, default=153)
    parser.add_argument("--skip-questions", type=int, default=0,
                        help="Skip this many records in the fixed split before evaluation.")
    parser.add_argument("--split-manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--subset-csv", default=None,
                        help="Evaluate an exported CSV subset of the selected split, in CSV order.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--memory-scope", default="session", choices=["none", "session", "persistent"])
    parser.add_argument("--memory-layout", default="global", choices=["global", "role_files"])
    parser.add_argument("--memory-race-probe", action="store_true")
    parser.add_argument("--detect-state-race", action="store_true")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    if args.limit_questions < 1 or args.batch_size < 1 or args.llm_concurrency < 1:
        raise ValueError("limit-questions, batch-size and llm-concurrency must be positive")
    if args.skip_questions < 0:
        raise ValueError("skip-questions must be non-negative")
    if not 0.0 <= args.density_threshold <= 1.0:
        raise ValueError("density-threshold must be between 0 and 1")
    _resolve_edge_threshold(args.density_threshold, args.edge_score_range)
    if args.edge_score_range is not None and not args.optimized_spatial:
        raise ValueError("--edge-score-range requires --optimized-spatial")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / datetime.now().strftime(
        f"{args.llm_name}_mmlupro_agent_selection_%Y-%m-%d_%H-%M-%S.txt"
    )
    log_file = log_path.open("w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = sys.stdout

    _, agent_specs = build_agent_specs("mmlupro")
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
        dataset="mmlupro",
    )

    agent_names = ["AnalyzeAgent"] * len(agent_specs)
    kwargs = get_kwargs(args.mode, len(agent_names))
    kwargs["node_kwargs"] = [{"role": agent.name} for agent in agent_specs]
    graph = Graph(
        domain="mmlupro",
        llm_name=args.llm_name,
        agent_names=agent_names,
        decision_method=args.decision_method,
        optimized_spatial=args.optimized_spatial,
        optimized_temporal=args.optimized_temporal,
        memory_scope=args.memory_scope,
        memory_layout=args.memory_layout,
        memory_race_probe=args.memory_race_probe,
        detect_state_race=args.detect_state_race,
        **kwargs,
    )

    dataset_val = load_split(args.split, args.split_manifest, args.subset_csv)
    if args.skip_questions >= len(dataset_val):
        raise ValueError("skip-questions must be smaller than the split size")
    dataset_val._total_df = dataset_val._total_df.iloc[
        args.skip_questions:args.skip_questions + args.limit_questions
    ].reset_index(drop=True)
    graph.data_manifest_hash = dataset_val.manifest_hash
    if args.load_model:
        _load_checkpoint(graph, args.load_model)

    print("[ExperimentDy] AgentSelection -> MMLU-Pro VGAE")
    print(f"[ExperimentDy] selection model: {args.selection_model_dir}")
    print(f"[ExperimentDy] candidate roles: {len(agent_names)}")
    print(f"[ExperimentDy] evaluation questions: {min(args.limit_questions, len(dataset_val))}")
    print(f"[ExperimentDy] split={args.split} positions={args.skip_questions + 1}-{args.skip_questions + len(dataset_val)}")
    print(f"[ExperimentDy] log: {log_path}")

    result_dir = Path(GDesigner_ROOT) / "result"
    result_dir.mkdir(parents=True, exist_ok=True)
    dataset_dump = []
    for index, record in enumerate(dataset_val):
        if index >= args.limit_questions:
            break
        input_dict = dataset_val.record_to_input(record)
        dataset_dump.append(
            {
                "task_id": args.skip_questions + index,
                "question_id": int(record["question_id"]),
                "task_text": input_dict.get("task", ""),
                "correct_answer": dataset_val.record_to_target_answer(record),
            }
        )
    (result_dir / "eval_dataset_mmlupro_agent_selection.json").write_text(
        json.dumps(dataset_dump, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    score = await evaluate(
        graph=graph,
        dataset=dataset_val,
        agent_selector=selector,
        num_rounds=args.num_rounds,
        limit_questions=args.limit_questions,
        eval_batch_size=args.batch_size,
        domain="mmlupro",
        density_threshold=args.density_threshold,
        edge_score_range=args.edge_score_range,
        llm_concurrency=args.llm_concurrency,
    )
    print(f"[MMLU-PRO AGENT SELECTION] Score: {score}")


if __name__ == "__main__":
    asyncio.run(main())
