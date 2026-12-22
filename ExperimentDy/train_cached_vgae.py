"""Train VGAE on nonzero, controlled single-edge outcomes without LLM execution."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from PrePrune.utils.answer_contract import ANSWER_CONTRACT


def load_labels(cache_path, result_dirs, audit_records=None):
    paths = [cache_path] if isinstance(cache_path, Path) else cache_path
    caches = {}
    cache = None
    for path in paths:
        raw = path.read_bytes()
        item = json.loads(raw)
        config = item["config"]
        if (config.get("answer_contract") != ANSWER_CONTRACT or config["split"] != "train"
                or config["memory"] != "none" or config["rounds"] != 1):
            raise ValueError("Expected current-contract, memory-free training cache")
        # Subset selection can differ; model, feature and execution settings cannot.
        comparable = {k: v for k, v in config.items() if k not in ("question_ids", "independent_only")}
        if cache is None:
            common_config = comparable
            cache = {"config": dict(config), "tasks": {}}
        elif comparable != common_config:
            raise ValueError("Incompatible baseline model, manifest or execution settings")
        for qid, task in item["tasks"].items():
            if qid in cache["tasks"] and cache["tasks"][qid] != task:
                raise ValueError(f"Conflicting baseline snapshots for question {qid}")
            cache["tasks"][qid] = task
        caches[hashlib.sha256(raw).hexdigest()] = item
    if cache is None:
        raise ValueError("No baseline caches")
    observations = {}
    seen = set()
    for directory in result_dirs:
        paths = sorted(directory.rglob("addition_*.json"))
        if not paths:
            raise ValueError(f"No addition results in {directory}")
        for path in paths:
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            added = json.loads(path.read_text(encoding="utf-8"))
            identity = added["config"]
            qid = str(identity["question_id"])
            retry_path = path.parent / f"retry_{qid}.json"
            if not retry_path.exists():
                raise ValueError(f"Missing retry control: {retry_path}")
            retry = json.loads(retry_path.read_text(encoding="utf-8"))
            if (identity.get("operation") != "add" or retry["config"].get("operation") != "retry"
                    or identity["baseline_sha256"] not in caches
                    or retry["config"]["baseline_sha256"] != identity["baseline_sha256"]
                    or retry["config"]["question_id"] != identity["question_id"]
                    or retry["config"]["added_edge"] != identity["added_edge"]):
                raise ValueError(f"Incompatible paired result: {path}")
            a, r = added["result"], retry["result"]
            if qid not in caches[identity["baseline_sha256"]]["tasks"]:
                raise ValueError(f"Task absent from referenced baseline: {path}")
            truth = cache["tasks"][qid]["results"]["independent"]["correct_answer"]
            if a["correct_answer"] != truth or r["correct_answer"] != truth:
                raise ValueError(f"Target mismatch: {path}")
            delta = int(a["added_answer"] == truth) - int(r["added_answer"] == truth)
            source, target = identity["added_edge"]
            roles = cache["tasks"][qid]["roles"]
            if source == target or source not in roles or target not in roles:
                raise ValueError(f"Invalid edge: {path}")
            observations.setdefault((qid, source, target), []).append({"delta": delta, "path": str(path.resolve())})
    # Repeated measurements do not become duplicate training samples.
    # Zero or contradictory repetitions are withheld, not relabeled as negatives.
    labels = []
    for (qid, source, target), records in observations.items():
        values = [record["delta"] for record in records]
        usable = values[0] != 0 and all(value == values[0] for value in values)
        if usable:
            labels.append((qid, source, target, int(values[0] > 0)))
        if audit_records is not None:
            audit_records.append({"question_id": qid, "source": source, "target": target,
                                  "observations": records, "usable": usable,
                                  "label": int(values[0] > 0) if usable else None,
                                  "reason": "consistent_nonzero" if usable else
                                  ("all_zero" if all(v == 0 for v in values) else "mixed_repeats")})
    return cache, labels, len(observations)


def split_labels(labels, debug_fit=False):
    qids = sorted({row[0] for row in labels})
    random.Random(42).shuffle(qids)
    holdout = set() if debug_fit else set(qids[:max(1, len(qids)//5)])
    return ([row for row in labels if row[0] not in holdout],
            [row for row in labels if row[0] in holdout], holdout)


def prediction_summary(rows):
    positive = [row for row in rows if row["label"] == 1]
    negative = [row for row in rows if row["label"] == 0]
    return {
        "positive_count": len(positive), "negative_count": len(negative),
        "positive_above_threshold": sum(row["probability"] >= 0.5 for row in positive),
        "negative_below_threshold": sum(row["probability"] < 0.5 for row in negative),
    }


def reduce_edge_loss(losses, labels, class_balanced=False):
    if not class_balanced:
        return losses.mean()
    positive = [i for i, label in enumerate(labels) if label == 1]
    negative = [i for i, label in enumerate(labels) if label == 0]
    if not positive or not negative:
        raise ValueError("Class-balanced loss requires both positive and negative training labels")
    return 0.5 * (losses[positive].mean() + losses[negative].mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, nargs="+")
    parser.add_argument("--result-dirs", required=True, nargs="+", type=Path)
    parser.add_argument("--save-model", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--debug-fit", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--kl-weight", type=float, default=0.00002)
    parser.add_argument("--class-balanced", action="store_true",
                        help="Give positive and negative mean BCE equal weight; evaluation remains unweighted")
    args = parser.parse_args()
    records = []
    cache, labels, observed = load_labels(args.cache, args.result_dirs, records)
    print(f"[AUDIT] observed_edges={observed} usable={len(labels)} "
          f"positive={sum(x[3] for x in labels)} negative={sum(1-x[3] for x in labels)}")
    train, valid, holdout = split_labels(labels, args.debug_fit)
    qids = {row[0] for row in labels}
    ready = (len(qids) >= 5 and {row[3] for row in train} == {0, 1}
             and {row[3] for row in valid} == {0, 1})
    print(f"[SPLIT] tasks={len(qids)} train_edges={len(train)} validation_edges={len(valid)} ready={ready}")
    if args.audit_output:
        if args.audit_output.exists():
            raise ValueError("Audit output already exists; choose a new path")
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(json.dumps({"records": records, "labels": labels,
            "train_question_ids": sorted({row[0] for row in train}),
            "validation_question_ids": sorted(holdout), "ready": ready,
            "note": "Readiness is a minimal guard, not evidence of adequate statistical power."}, indent=2), encoding="utf-8")
    if args.audit_only:
        return
    if not labels:
        raise ValueError("No nonzero consistent supervision")
    if args.save_model is None or args.save_model.exists():
        raise ValueError("Provide a new --save-model path; existing checkpoints are not overwritten")
    metrics_path = args.save_model.with_suffix(".metrics.json")
    if metrics_path.exists():
        raise ValueError("Metrics file already exists; choose a new --save-model path")
    if args.epochs < 1 or args.lr <= 0 or args.kl_weight < 0:
        raise ValueError("Invalid training hyperparameters")
    if not args.debug_fit and not ready:
        raise ValueError("Insufficient tasks/classes after task-level split; use --debug-fit only for gradient checks")
    if args.class_balanced and {row[3] for row in train} != {0, 1}:
        raise ValueError("Class-balanced training requires both label classes")

    import torch
    import torch.nn.functional as F
    from PrePrune.graph.vgae_graph import Graph
    from ExperimentDy.train_mmlu_vgae import _checkpoint_schema
    import ExperimentDy.collect_mmlupro_communication  # Register runtime agents/prompts.

    torch.manual_seed(42)
    config = cache["config"]
    graph = Graph(domain="mmlupro", llm_name=config["llm_name"],
                  agent_names=["AnalyzeAgent"] * len(config["role_order"]),
                  decision_method="FinalRefer", optimized_spatial=True,
                  node_kwargs=[{"role": role} for role in config["role_order"]],
                  memory_scope="none", memory_layout="global")
    graph.data_manifest_hash = config["manifest"]
    indices = {node.role: i for i, node in enumerate(graph.nodes.values())}
    optimizer = torch.optim.Adam(graph.vgae.parameters(), lr=args.lr)

    def loss_for(rows, class_balanced=False):
        losses, kls = [], []
        for qid, source, target, label in rows:
            task = cache["tasks"][qid]
            graph.generate_spatial_logits(task["task"], task["roles"], task["scores"])
            probability = graph.last_mean_prob_matrix[indices[source], indices[target]]
            losses.append(F.binary_cross_entropy(probability, probability.new_tensor(float(label))))
            kls.append(graph.kl_loss)
        values = torch.stack(losses)
        return (reduce_edge_loss(values, [row[3] for row in rows], class_balanced),
                torch.stack(kls).mean(), values.mean())

    def predictions():
        rows = []
        graph.vgae.eval()
        with torch.no_grad():
            for qid, source, target, label in labels:
                task = cache["tasks"][qid]
                graph.generate_spatial_logits(task["task"], task["roles"], task["scores"])
                rows.append({"question_id": qid, "source": source, "target": target,
                             "label": label, "split": "validation" if qid in holdout else "train",
                             "probability": float(graph.last_mean_prob_matrix[indices[source], indices[target]])})
        return rows

    best = float("inf")
    initial_predictions = predictions()
    history = []
    best_predictions = []
    best_epoch = None
    for epoch in range(args.epochs):
        graph.vgae.train()
        optimizer.zero_grad()
        objective, kl, bce = loss_for(train, args.class_balanced)
        loss = objective + args.kl_weight * min(1.0, (epoch+1)/10) * kl
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        norm = sum(float(p.grad.abs().sum()) for p in graph.vgae.decoder.parameters() if p.grad is not None)
        if not norm > 0:
            raise RuntimeError("Decoder has no usable gradient")
        torch.nn.utils.clip_grad_norm_(graph.vgae.parameters(), 5.0)
        optimizer.step()
        graph.vgae.eval()
        with torch.no_grad():
            evaluation, _, _ = loss_for(valid or train)
        if not torch.isfinite(evaluation):
            raise RuntimeError("Nonfinite evaluation loss")
        history.append({"epoch": epoch+1, "train_bce": bce.item(), "kl": kl.item(),
                        "train_edge_objective": objective.item(),
                        "total_loss": loss.item(), "decoder_grad": norm,
                        "evaluation_bce": evaluation.item()})
        print(f"[OFFLINE] epoch={epoch+1} bce={bce.item():.6f} edge_objective={objective.item():.6f} kl={kl.item():.6f} "
              f"decoder_grad={norm:.6f} {'debug_fit' if args.debug_fit else 'validation_bce'}={evaluation.item():.6f}")
        if evaluation.item() < best:
            best = evaluation.item()
            best_epoch = epoch+1
            best_predictions = predictions()
            args.save_model.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"vgae": graph.vgae.state_dict(), "schema": _checkpoint_schema(graph),
                        "memory_state": {}, "offline_metadata": {
                            "debug_only": args.debug_fit, "answer_contract": ANSWER_CONTRACT,
                            "class_balanced": args.class_balanced,
                            "checkpoint_selection": "unweighted_bce",
                            "llm_name": config["llm_name"], "epoch": epoch+1,
                            "train_question_ids": sorted({row[0] for row in train}),
                            "validation_question_ids": sorted(holdout), "best_bce": best,
                            "cache_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in args.cache],
                            "result_dirs": [str(p.resolve()) for p in args.result_dirs]}}, args.save_model)
        metrics_path.write_text(json.dumps({"debug_only": args.debug_fit,
            "class_balanced": args.class_balanced, "checkpoint_selection": "unweighted_bce",
            "evaluation_kind": "training_fit" if args.debug_fit else "held_out_bce",
            "threshold": 0.5, "best_epoch": best_epoch, "best_bce": best,
            "history": history, "initial_predictions": initial_predictions,
            "best_predictions": best_predictions,
            "train_summary": prediction_summary([r for r in best_predictions if r["split"] == "train"]),
            "validation_summary": prediction_summary([r for r in best_predictions if r["split"] == "validation"]),
            "observations": records}, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.save_model}; debug_only={args.debug_fit}")
    print(f"[METRICS] {metrics_path}")
    print("[TRAIN FIT]", prediction_summary([r for r in best_predictions if r["split"] == "train"]))


if __name__ == "__main__":
    main()
