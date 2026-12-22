"""Replay one edge deletion using cached, unaffected agent outputs."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
from PrePrune.utils.answer_contract import ANSWER_CONTRACT, parse_final_answer


def replay_plan(roles, edges, removed):
    edges = [tuple(edge) for edge in edges]
    removed = tuple(removed)
    if removed not in edges:
        raise ValueError("Requested edge is absent from the baseline")
    if len(set(roles)) != len(roles):
        raise ValueError("Duplicate roles")
    if any(s not in roles or t not in roles or s == t for s, t in edges):
        raise ValueError("Invalid baseline edges")
    remaining = [edge for edge in edges if edge != removed]
    pending, order = list(roles), []
    while pending:
        ready = [r for r in pending if all(s in order for s, t in edges if t == r)]
        if not ready:
            raise ValueError("Baseline contains a cycle")
        order.extend(ready)
        pending = [r for r in pending if r not in ready]
    affected = {removed[1]}
    for role in order:
        if any(s in affected and t == role for s, t in remaining):
            affected.add(role)
    return remaining, [r for r in order if r in affected]


def addition_plan(roles, edges, added):
    if edges:
        raise ValueError("Single-edge addition requires an independent baseline")
    source, target = added
    if len(set(roles)) != len(roles) or source not in roles or target not in roles or source == target:
        raise ValueError("Invalid added edge")
    return [(source, target)], [target]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--question-id", required=True, type=int)
    parser.add_argument("--source-role", required=True)
    parser.add_argument("--target-role", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--operation", choices=("remove", "add", "retry"), default="remove")
    args = parser.parse_args(argv)
    if args.cache.resolve() == args.output.resolve():
        raise ValueError("Output must not overwrite the baseline cache")
    baseline_bytes = args.cache.read_bytes()
    baseline = json.loads(baseline_bytes)
    config = baseline["config"]
    if config.get("answer_contract") != ANSWER_CONTRACT:
        raise ValueError("Old prompt contract; collect a new baseline into a separate file")
    if config["split"] != "train" or config["memory"] != "none" or config["rounds"] != 1:
        raise ValueError("Only single-round, memory-free training caches are supported")
    task = baseline["tasks"][str(args.question_id)]
    result = task["results"]["independent" if args.operation in ("add", "retry") else "dag"]
    if "execution" not in result:
        raise ValueError("Baseline has no saved prompts/outputs; cannot replay")
    execution = result["execution"]
    snapshots = {node["role"]: node for node in execution["agents"]}
    edges = [(e["source_role"], e["target_role"]) for e in result["executed_edges"]]
    plan = addition_plan if args.operation in ("add", "retry") else replay_plan
    remaining, affected = plan(task["roles"], edges, (args.source_role, args.target_role))
    if args.operation == "retry":
        remaining = []
    if set(snapshots) != set(task["roles"]):
        raise ValueError("Baseline node snapshots are incomplete")
    for node in [*snapshots.values(), execution["decision"]]:
        if not node.get("prompt") or not node.get("outputs"):
            raise ValueError("Missing baseline prompt or output")
    if any(not parse_final_answer(node["outputs"][0]) for node in snapshots.values()):
        raise ValueError("Baseline agent violates FINAL_ANSWER contract")
    identity = {"version": 1, "baseline_sha256": hashlib.sha256(baseline_bytes).hexdigest(),
                "question_id": args.question_id, "removed_edge": [args.source_role, args.target_role]}
    if args.operation in ("add", "retry"):
        identity["added_edge"] = identity.pop("removed_edge")
        identity["operation"] = args.operation
        if any(snap["prompt"].get("spatial_info") or snap["prompt"].get("temporal_info")
               for snap in snapshots.values()):
            raise ValueError("Independent baseline contains incoming agent messages")
    state = {"config": identity, "affected_roles": affected, "completed_nodes": {}}
    if args.output.exists():
        state = json.loads(args.output.read_text(encoding="utf-8"))
        if state["config"] != identity:
            raise ValueError("Replay configuration changed; choose a new output file")
        if "result" in state:
            print("[CACHE HIT]", json.dumps(state["result"], ensure_ascii=False))
            return

    from ExperimentDy.collect_mmlupro_communication import save_cache, execution_snapshot
    from PrePrune.agents.analyze_agent import AnalyzeAgent
    from PrePrune.agents.final_decision import FinalRefer
    from PrePrune.utils.globals import Cost, PromptTokens, CompletionTokens
    from datasets.mmlupro_dataset import MMLUProDataset
    from types import SimpleNamespace

    dataset = MMLUProDataset.__new__(MMLUProDataset)
    nodes = {role: AnalyzeAgent(id=snap["node_id"], role=role, domain="mmlupro",
                               llm_name=config["llm_name"]) for role, snap in snapshots.items()}
    for role, node in nodes.items():
        node.outputs = copy.deepcopy(snapshots[role]["outputs"])
        node.last_prompt = copy.deepcopy(snapshots[role]["prompt"])
    # Preserve each receiver's original predecessor order and identifiers.
    by_id = {node.id: node for node in nodes.values()}
    for role, snap in snapshots.items():
        for predecessor_id in snap["prompt"]["spatial_info"]:
            source = by_id[predecessor_id]
            if (source.role, role) in remaining:
                source.add_successor(nodes[role])
    if args.operation == "add":
        nodes[args.source_role].add_successor(nodes[args.target_role])
    actual = {(r, s.role) for r, n in nodes.items() for s in n.spatial_successors}
    if actual != set(remaining):
        raise ValueError("Cached predecessor information disagrees with baseline edges")
    decision = FinalRefer(id=execution["decision"]["node_id"], domain="mmlupro",
                          llm_name=config["llm_name"])
    for predecessor_id in execution["decision"]["prompt"]["spatial_info"]:
        by_id[predecessor_id].add_successor(decision)
    if len(decision.spatial_predecessors) != len(nodes):
        raise ValueError("Baseline decision inputs are incomplete")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_cache(args.output, state)
    for key, node in [(r, nodes[r]) for r in affected] + [("decision", decision)]:
        if key in state["completed_nodes"]:
            saved = state["completed_nodes"][key]
            node.outputs = copy.deepcopy(saved["outputs"])
            node.last_prompt = copy.deepcopy(saved["prompt"])
            print(f"[CACHE HIT] {key}")
            continue
        counters = (Cost.instance(), PromptTokens.instance(), CompletionTokens.instance())
        before = [c.value for c in counters]
        start = time.perf_counter()
        node.execute({"task": task["task"]}, temperature=config["temperature"])
        if getattr(node, "last_execution_failed", False) or not node.outputs or any(
            value is None or not str(value).strip() or value == "None" for value in node.outputs
        ):
            raise RuntimeError(f"Failed node {key}; rerun the same command to retry")
        if key == "decision" and dataset.postprocess_answer(node.outputs) not in list("ABCDEFGHIJ"):
            raise RuntimeError("Invalid decision answer; not cached")
        if key != "decision" and not parse_final_answer(node.outputs[0]):
            raise RuntimeError("Invalid FINAL_ANSWER format; node not cached")
        state["completed_nodes"][key] = {
            "outputs": copy.deepcopy(node.outputs), "prompt": copy.deepcopy(node.last_prompt),
            "seconds": time.perf_counter() - start, "cost": counters[0].value - before[0],
            "prompt_tokens": counters[1].value - before[1],
            "completion_tokens": counters[2].value - before[2],
        }
        save_cache(args.output, state)
        print(f"[SAVED] {key}")
    answer = dataset.postprocess_answer(decision.outputs)
    correct = answer == result["correct_answer"]
    state["result"] = {
        "baseline_answer": result["answer"], "ablated_answer": answer,
        "correct_answer": result["correct_answer"], "baseline_correct": result["is_correct"],
        "ablated_correct": correct, "communication_delta": int(result["is_correct"]) - int(correct),
        "remaining_edges": remaining, "reused_roles": [r for r in nodes if r not in affected],
        "execution": execution_snapshot(SimpleNamespace(nodes=nodes, decision_node=decision), task["roles"]),
    }
    if args.operation in ("add", "retry"):
        state["result"]["added_answer"] = state["result"].pop("ablated_answer")
        state["result"]["added_correct"] = state["result"].pop("ablated_correct")
        state["result"]["communication_delta"] = int(correct) - int(result["is_correct"])
        state["result"]["receiver_answer"] = parse_final_answer(nodes[args.target_role].outputs[0])
    save_cache(args.output, state)
    print(f"[DONE] operation={args.operation} baseline={result['answer']} replay={answer} delta={state['result']['communication_delta']}")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
