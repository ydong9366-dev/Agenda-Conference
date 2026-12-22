"""Evaluate the effect of capability dimension count M on selection."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from AgentSelection.coverage import CapabilityCoverageModel
from AgentSelection.dataset_config import build_agent_specs
from AgentSelection.score_mlp.dataset import load_score_rows, split_rows_by_task
from AgentSelection.score_mlp.predict import CompatibilityScorePredictor
from AgentSelection.selector import greedy_marginal_select, score_agents_with_mlp


def evaluate(
    input_path: str | Path,
    model_dir: str | Path,
    max_agents: int = 3,
    f2_weight: float = 0.3,
    max_clusters: int = 8,
    seed: int = 42,
    device: str = "cpu",
    evaluation_split: str = "validation",
) -> dict[str, Any]:
    rows = load_score_rows(input_path)
    train_rows, validation_rows, test_rows = split_rows_by_task(rows, 0.15, 0.15, seed)
    if evaluation_split not in {"validation", "test"}:
        raise ValueError("evaluation_split must be 'validation' or 'test'")
    evaluation_rows = validation_rows if evaluation_split == "validation" else test_rows
    predictor = CompatibilityScorePredictor(model_dir, device)
    train_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in train_rows:
        train_by_dataset[str(row["dataset"])].append(row)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in evaluation_rows:
        grouped[(str(row["dataset"]), str(row["split"]), str(row["task_id"]))].append(row)

    results: dict[str, Any] = {}
    for dataset in sorted({key[0] for key in grouped}):
        _, agent_specs = build_agent_specs(dataset)
        dataset_train_rows = train_by_dataset[dataset]
        train_task_keys = {
            (str(row.get("split", "")), str(row["task_id"]))
            for row in dataset_train_rows
        }
        max_m = min(max_clusters, max(1, len(train_task_keys)))
        coverage_models = {
            m: CapabilityCoverageModel.fit_from_score_rows(
                dataset_train_rows,
                [agent.agent_id for agent in agent_specs],
                seed=seed,
                temperature=0.25,
                n_clusters=m,
            )
            for m in range(1, max_m + 1)
        }
        prepared_tasks = []
        for task_key, task_rows in grouped.items():
            if task_key[0] != dataset:
                continue
            row_by_agent = {str(row["agent_id"]): row for row in task_rows}
            runtime_agents = [
                {
                    "agent_id": agent.agent_id,
                    "agent_name": agent.name,
                    "agent_description": agent.description,
                    "cosine_score": float(row_by_agent[agent.agent_id]["cosine_score"]),
                }
                for agent in agent_specs
                if agent.agent_id in row_by_agent
            ]
            task_text = str(task_rows[0]["task_text"])
            scored_agents = score_agents_with_mlp(task_text, runtime_agents, predictor)
            prepared_tasks.append(
                {
                    "task_rows": task_rows,
                    "scored_agents": scored_agents,
                }
            )
        dataset_results = []
        for m in range(1, max_m + 1):
            coverage_model = coverage_models[m]
            selected_targets = []
            oracle_targets = []
            overlaps = []
            for prepared in prepared_tasks:
                task_rows = prepared["task_rows"]
                scored_agents = [dict(agent) for agent in prepared["scored_agents"]]
                weights, coverages = coverage_model.from_agent_scores(
                    {
                        str(agent["agent_id"]): float(agent["compatibility_score"])
                        for agent in scored_agents
                    }
                )
                coverage_by_agent = {
                    agent_id: coverage
                    for agent_id, coverage in zip(coverage_model.agent_ids, coverages)
                }
                for agent in scored_agents:
                    agent["capability_coverage"] = coverage_by_agent[
                        str(agent["agent_id"])
                    ].tolist()
                selected = greedy_marginal_select(
                    scored_agents,
                    max_agents=max_agents,
                    f2_weight=f2_weight,
                    capability_weights=weights,
                )
                target_by_agent = {
                    str(row["agent_id"]): float(row["hybrid_score"])
                    for row in task_rows
                }
                selected_ids = [str(agent["agent_id"]) for agent in selected]
                oracle_ids = [
                    str(row["agent_id"])
                    for row in sorted(
                        task_rows,
                        key=lambda row: float(row["hybrid_score"]),
                        reverse=True,
                    )[:max_agents]
                ]
                selected_targets.append(
                    np.mean([target_by_agent[agent_id] for agent_id in selected_ids])
                )
                oracle_targets.append(
                    np.mean([target_by_agent[agent_id] for agent_id in oracle_ids])
                )
                overlaps.append(
                    len(set(selected_ids) & set(oracle_ids))
                    / max(1, min(max_agents, len(oracle_ids)))
                )
            dataset_results.append(
                {
                    "M": m,
                    "evaluation_split": evaluation_split,
                    "evaluation_tasks": len(selected_targets),
                    "silhouette": coverage_model.silhouette,
                    "mean_selected_hybrid@k": float(np.mean(selected_targets)),
                    "mean_oracle_hybrid@k": float(np.mean(oracle_targets)),
                    "ranking_overlap@k": float(np.mean(overlaps)),
                }
            )
        results[dataset] = dataset_results
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate F2 across different M values.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", default="result/agent_selection/f2_m_sensitivity.json")
    parser.add_argument("--max-agents", type=int, default=3)
    parser.add_argument("--f2-weight", type=float, default=0.3)
    parser.add_argument("--max-clusters", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--evaluation-split",
        default="validation",
        choices=["validation", "test"],
    )
    args = parser.parse_args()
    results = evaluate(
        args.input,
        args.model_dir,
        max_agents=args.max_agents,
        f2_weight=args.f2_weight,
        max_clusters=args.max_clusters,
        seed=args.seed,
        device=args.device,
        evaluation_split=args.evaluation_split,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
