"""Fit a dataset-specific capability model for the F2 utility."""

from __future__ import annotations

import argparse
from pathlib import Path

from AgentSelection.coverage import CapabilityCoverageModel
from AgentSelection.dataset_config import build_agent_specs, normalize_dataset_name
from AgentSelection.score_mlp.dataset import load_score_rows, split_rows_by_task


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit capability clusters for F2.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-clusters", type=int, default=8)
    parser.add_argument("--n-clusters", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_score_rows(args.input)
    dataset_name = normalize_dataset_name(args.dataset)
    dataset_rows = [row for row in rows if str(row["dataset"]).lower() == dataset_name]
    train_rows, _, _ = split_rows_by_task(
        dataset_rows,
        validation_ratio=0.15,
        test_ratio=0.15,
        seed=args.seed,
    )
    _, agents = build_agent_specs(args.dataset)
    model = CapabilityCoverageModel.fit_from_score_rows(
        train_rows,
        [agent.agent_id for agent in agents],
        max_clusters=args.max_clusters,
        seed=args.seed,
        temperature=args.temperature,
        n_clusters=args.n_clusters,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    print("Silhouette scores:")
    print("  M=1: N/A")
    for cluster_count, score in sorted((model.silhouette_scores or {}).items()):
        print(f"  M={cluster_count}: {score:.6f}")
    print(
        f"Saved capability model: {output} "
        f"(M={model.selected_k}, silhouette={model.silhouette})"
    )


if __name__ == "__main__":
    main()
