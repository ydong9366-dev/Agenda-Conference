"""Inspect cached-task VGAE predictions and runtime DAGs without LLM calls."""

import argparse
import hashlib
import json
from pathlib import Path

from ExperimentDy.train_cached_vgae import load_labels


def summarize(tasks):
    probabilities = sorted(edge["probability"] for task in tasks for edge in task["edges"])
    multi = [task for task in tasks if len(task["roles"]) > 1]
    return {
        "tasks": len(tasks), "multi_agent_tasks": len(multi),
        "empty_multi_agent_graphs": sum(not task["runtime_edges"] for task in multi),
        "candidate_edges": len(probabilities),
        "threshold_edges": sum(task["threshold_edge_count"] for task in tasks),
        "runtime_edges": sum(len(task["runtime_edges"]) for task in tasks),
        "probability_min": min(probabilities) if probabilities else None,
        "probability_max": max(probabilities) if probabilities else None,
        "probability_mean": sum(probabilities) / len(probabilities) if probabilities else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, nargs="+")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new report path")
    cache, _, _ = load_labels(args.cache, [])

    import torch
    import ExperimentDy.collect_mmlupro_communication  # Register agents/prompts.
    from ExperimentDy.train_mmlu_vgae import _load_checkpoint
    from PrePrune.graph.vgae_graph import Graph

    config = cache["config"]
    graph = Graph(domain="mmlupro", llm_name=config["llm_name"],
                  agent_names=["AnalyzeAgent"] * len(config["role_order"]),
                  decision_method="FinalRefer", optimized_spatial=True,
                  node_kwargs=[{"role": role} for role in config["role_order"]],
                  memory_scope="none", memory_layout="global")
    graph.data_manifest_hash = config["manifest"]
    checkpoint = _load_checkpoint(graph, str(args.checkpoint))
    metadata = checkpoint["offline_metadata"]
    if metadata["llm_name"] != config["llm_name"]:
        raise ValueError("Checkpoint and cached execution use different LLMs")
    train_ids = set(map(str, metadata["train_question_ids"]))
    graph.vgae.eval()
    nodes = list(graph.nodes.values())
    indices = {node.role: i for i, node in enumerate(nodes)}
    tasks = []
    direction_rows = {}
    with torch.no_grad():
        for qid, task in cache["tasks"].items():
            graph.generate_spatial_logits(task["task"], task["roles"], task["scores"])
            probability = graph.last_mean_prob_matrix.clone()
            if not torch.isfinite(probability).all():
                raise RuntimeError(f"Nonfinite probabilities for {qid}")
            if not torch.allclose(probability, graph.last_prob_matrix):
                raise RuntimeError("Evaluation does not use posterior-mean probabilities")
            graph.construct_spatial_connection(agent_res_name=task["roles"], threshold=0.5)
            actual = {(node.role, successor.role) for node in nodes
                      for successor in node.spatial_successors}
            # Repeat the actual runtime path to detect stochastic evaluation/state leaks.
            graph.generate_spatial_logits(task["task"], task["roles"], task["scores"])
            if not torch.allclose(probability, graph.last_mean_prob_matrix, atol=1e-7, rtol=0):
                raise RuntimeError(f"Nondeterministic probabilities for {qid}")
            graph.construct_spatial_connection(agent_res_name=task["roles"], threshold=0.5)
            if actual != {(node.role, successor.role) for node in nodes
                          for successor in node.spatial_successors}:
                raise RuntimeError(f"Nondeterministic topology for {qid}")
            edges = []
            for source in task["roles"]:
                for target in task["roles"]:
                    if source == target:
                        continue
                    value = float(probability[indices[source], indices[target]])
                    selected = (source, target) in actual
                    if selected and value < 0.5:
                        raise RuntimeError("Runtime selected a below-threshold edge")
                    edges.append({"source": source, "target": target, "probability": value,
                                  "threshold_pass": value >= 0.5, "runtime_selected": selected})
                    direction_rows.setdefault(f"{source}->{target}", []).append({
                        "question_id": qid, "training_task": qid in train_ids,
                        "probability": value, "runtime_selected": selected})
            row = {"question_id": qid, "training_task": qid in train_ids,
                   "roles": task["roles"], "edges": edges,
                   "threshold_edge_count": sum(edge["threshold_pass"] for edge in edges),
                   "runtime_edges": sorted(actual)}
            tasks.append(row)
            print(f"[TOPOLOGY] qid={qid} train={qid in train_ids} "
                  f"candidates={len(edges)} threshold={row['threshold_edge_count']} actual={len(actual)}")
    summaries = {"training": summarize([row for row in tasks if row["training_task"]]),
                 "not_used_in_fit": summarize([row for row in tasks if not row["training_task"]])}
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "cache_sha256": {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in args.cache},
        "debug_only": metadata["debug_only"], "threshold": 0.5,
        "mode": "FullConnected masks; runtime cycle prevention; posterior mean; no LLM calls",
        "repeatability_check_passed": True, "summary": summaries,
        "tasks": tasks, "directions_across_tasks": direction_rows,
        "note": "Exploratory topology diagnostic, not held-out accuracy or probability calibration. "
                "Other cached tasks have been inspected previously. Zero-delta observations are not negatives. "
                "Runtime edges are constructed, not executed; no task success is measured.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))
    print(f"[SAVED] {args.output}")


if __name__ == "__main__":
    main()
