"""Audit receiver and final outcomes from existing paired caches, without LLM calls."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from ExperimentDy.train_cached_vgae import load_labels
from PrePrune.utils.answer_contract import parse_final_answer


def repeat_status(values):
    if len(values) == 1:
        return "single_observation"
    return "consistent_observations" if len(set(values)) == 1 else "mixed_observations"


def summarize(rows):
    return {
        "paired_observations": len(rows),
        "tasks": len({row["question_id"] for row in rows}),
        "receiver_delta_counts": dict(Counter(str(row["receiver_delta"]) for row in rows)),
        "final_delta_counts": dict(Counter(str(row["final_delta"]) for row in rows)),
        "joint_counts_receiver_then_final": dict(Counter(
            f"{row['receiver_delta']},{row['final_delta']}" for row in rows)),
        "receiver_answer_changed": sum(row["receiver_add"] != row["receiver_retry"] for row in rows),
        "final_answer_changed": sum(row["final_add"] != row["final_retry"] for row in rows),
        "receiver_improved_final_unchanged": sum(
            row["receiver_delta"] == 1 and row["final_delta"] == 0 for row in rows),
        "receiver_harmed_final_unchanged": sum(
            row["receiver_delta"] == -1 and row["final_delta"] == 0 for row in rows),
        "recorded_add_cost": sum(row["add_cost"] for row in rows),
        "recorded_retry_cost": sum(row["retry_cost"] for row in rows),
        "recorded_add_tokens": sum(row["add_tokens"] for row in rows),
        "recorded_retry_tokens": sum(row["retry_tokens"] for row in rows),
    }


def inspect_arm(state, baseline, source, target, operation):
    result = state["result"]
    original = {node["role"]: node for node in baseline["execution"]["agents"]}
    nodes = {node["role"]: node for node in result["execution"]["agents"]}
    if set(nodes) != set(original) or set(state["completed_nodes"]) != {target, "decision"}:
        raise ValueError("Unexpected replayed nodes")
    if result["remaining_edges"] != ([[source, target]] if operation == "add" else []):
        raise ValueError("Unexpected replay topology")
    for role, node in nodes.items():
        if not parse_final_answer(node["outputs"][0]):
            raise ValueError("Invalid agent answer contract")
        if role != target and node != original[role]:
            raise ValueError("Unaffected peer changed")
    receiver = nodes[target]
    prompt = receiver["prompt"]
    if prompt["temporal_info"] or prompt["system"] != original[target]["prompt"]["system"]:
        raise ValueError("Receiver execution conditions changed")
    if operation == "retry":
        if prompt != original[target]["prompt"] or prompt["spatial_info"]:
            raise ValueError("Retry did not reuse the independent prompt")
    else:
        expected = {original[source]["node_id"]: {
            "role": source, "output": original[source]["outputs"][0]}}
        if prompt["spatial_info"] != expected or original[source]["outputs"][0] not in prompt["user"]:
            raise ValueError("Communication message missing or altered")
    decision = result["execution"]["decision"]
    info = decision["prompt"]["spatial_info"]
    expected = {node["node_id"]: {"role": node["role"], "output": node["outputs"][0]}
                for node in nodes.values()}
    if info != expected or any(node["outputs"][0] not in decision["prompt"]["user"]
                               for node in nodes.values()):
        raise ValueError("Aggregator did not receive current outputs")
    answer = decision["outputs"][0].strip()
    receiver_answer = parse_final_answer(receiver["outputs"][0])
    if (answer not in list("ABCDEFGHIJ") or answer != result["added_answer"]
            or receiver_answer != result["receiver_answer"]
            or result["added_correct"] != (answer == result["correct_answer"])):
        raise ValueError("Stored answer or correctness mismatch")
    completed = state["completed_nodes"].values()
    cost = sum(node["cost"] for node in completed)
    tokens = sum(node["prompt_tokens"] + node["completion_tokens"] for node in completed)
    return receiver_answer, answer, cost, tokens


def audit(cache_paths, result_dirs):
    records = []
    cache, labels, _ = load_labels(cache_paths, result_dirs, records)
    rows, groups = [], []
    for record in records:
        qid, source, target = record["question_id"], record["source"], record["target"]
        baseline = cache["tasks"][qid]["results"]["independent"]
        truth = baseline["correct_answer"]
        group_rows = []
        for observation in record["observations"]:
            path = Path(observation["path"])
            added = json.loads(path.read_text(encoding="utf-8"))
            retry = json.loads((path.parent / f"retry_{qid}.json").read_text(encoding="utf-8"))
            if retry["config"] != dict(added["config"], operation="retry"):
                raise ValueError(f"Mismatched paired configuration: {path}")
            ra, fa, ca, ta = inspect_arm(added, baseline, source, target, "add")
            rr, fr, cr, tr = inspect_arm(retry, baseline, source, target, "retry")
            row = {"question_id": qid, "source": source, "target": target,
                   "path": str(path), "experiment": path.parent.name,
                   "correct_answer": truth, "baseline_final": baseline["answer"],
                   "receiver_add": ra, "receiver_retry": rr, "final_add": fa, "final_retry": fr,
                   "receiver_delta": int(ra == truth) - int(rr == truth),
                   "final_delta": int(fa == truth) - int(fr == truth),
                   "add_cost": ca, "retry_cost": cr, "add_tokens": ta, "retry_tokens": tr}
            rows.append(row)
            group_rows.append(row)
        receiver_values = [row["receiver_delta"] for row in group_rows]
        final_values = [row["final_delta"] for row in group_rows]
        groups.append({"question_id": qid, "source": source, "target": target,
                       "receiver_deltas": receiver_values, "final_deltas": final_values,
                       "receiver_repeat_status": repeat_status(receiver_values),
                       "final_repeat_status": repeat_status(final_values),
                       "current_training_usable": record["usable"],
                       "current_training_reason": record["reason"]})
    return {"summary": summarize(rows), "unique_task_edges": len(groups),
            "current_training_labels": labels,
            "per_experiment": {name: summarize([r for r in rows if r["experiment"] == name])
                               for name in sorted({row["experiment"] for row in rows})},
            "groups": groups, "observations": rows,
            "cache_sha256": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in cache_paths},
            "trace_checks_passed": True,
            "notes": ["Descriptive audit of selected training tasks, not an unbiased population estimate.",
                      "Repeated observations are grouped and must not be treated as independent tasks.",
                      "Single observations are not evidence of repeatability; consistent repeats are not proof of stability.",
                      "Receiver improvement with unchanged final correctness is not a final-task positive label.",
                      "Zero observed accuracy delta does not prove zero expected communication value.",
                      "Costs are cached successful-node totals; exclude baseline, selection and uncached failed calls.",
                      "No labels, checkpoints, prompts or original caches were modified."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caches", nargs="+", required=True, type=Path)
    parser.add_argument("--result-dirs", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new report path")
    report = audit(args.caches, args.result_dirs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Unique task edges: {report['unique_task_edges']}; labels: {len(report['current_training_labels'])}")
    for group in report["groups"]:
        if any(group["receiver_deltas"]) or any(group["final_deltas"]):
            print(json.dumps(group))
    print(f"[SAVED] {args.output}")


if __name__ == "__main__":
    main()
