"""Bounded full-rollout recheck of two memory-free graph-policy contrast cases."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import time

from ExperimentDy.confirm_cached_interventions import decision_answer, save_state
from ExperimentDy.online_edge_replay import execution_snapshot, _topological_order


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def select_cases(trace_file, start, end, role_order):
    groups = {}
    with trace_file.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if (row.get("phase") == "train_vgae_graph_policy"
                    and start <= row["timestamp"] <= end):
                groups.setdefault(row["task"], []).append(row)
    cases = {}
    for task, rows in groups.items():
        if len({r["is_correct"] for r in rows}) < 2:
            continue
        rows.sort(key=lambda r: r["extra"]["sample_index"])
        roles = rows[0]["selected_agents"]
        if len(rows) != 2 or len(roles) != 2 or set(roles) - set(role_order):
            raise ValueError("Recheck expects two samples with the same two agents")
        variants, node_ids = [], {}
        for row in rows:
            extra = row["extra"]
            if (row["domain"] != "mmlupro" or not extra["valid_group"]
                    or extra["failed_nodes"] or extra["graph_samples"] != 2
                    or extra["llm_name"] != "qwen-plus" or extra["llm_temperature"] != 0
                    or row["selected_agents"] != roles
                    or row["correct_answer"] != rows[0]["correct_answer"]
                    or row["is_correct"] != (row["answer"] == row["correct_answer"])):
                raise ValueError("Contrast metadata differs from the expected protocol")
            edges = sorted([e["source_role"], e["target_role"]] for e in row["executed_edges"])
            if len(edges) != 1:
                raise ValueError("This diagnostic expects one directed edge per graph")
            _topological_order(roles, edges)
            if edges not in variants:
                variants.append(edges)
            for edge in row["executed_edges"]:
                for side in ("source", "target"):
                    role, node_id = edge[f"{side}_role"], edge[f"{side}_id"]
                    if role in node_ids and node_ids[role] != node_id:
                        raise ValueError("Node IDs changed between candidates")
                    node_ids[role] = node_id
        if len(set(node_ids.values())) != 2:
            raise ValueError("Node IDs must be unique")
        key = fingerprint(task)[:16]
        cases[key] = {
            "task": task, "correct_answer": rows[0]["correct_answer"],
            "roles": [r for r in role_order if r in roles], "node_ids": node_ids,
            "variants": variants, "source_hash": fingerprint(rows),
            "historical_answers": [r["answer"] for r in rows],
            "kind": "same_topology" if len(variants) == 1 else "direction_comparison",
        }
    if len(cases) != 2 or sorted(len(c["variants"]) for c in cases.values()) != [1, 2]:
        raise ValueError("Expected exactly one same-topology and one opposite-direction contrast")
    return cases


def schedule(cases):
    # Reverse direction order in repetition two (AB then BA).
    for repeat in range(2):
        for key, case in cases.items():
            indices = list(range(len(case["variants"])))
            for variant in indices if repeat == 0 else reversed(indices):
                yield key, repeat, variant


def make_nodes(case):
    from PrePrune.agents.analyze_agent import AnalyzeAgent
    from PrePrune.agents.final_decision import FinalRefer
    import PrePrune.llm.gpt_chat  # noqa: F401
    import PrePrune.prompt.mmlupro_prompt_set  # noqa: F401

    nodes = {role: AnalyzeAgent(id=case["node_ids"][role], role=role,
                               domain="mmlupro", llm_name="qwen-plus")
             for role in case["roles"]}
    decision = FinalRefer(id="recheck_decision", domain="mmlupro", llm_name="qwen-plus")
    return nodes, decision


async def execute_arm(case, edges):
    nodes, decision = make_nodes(case)
    for node in [*nodes.values(), decision]:
        if node.memory_bank or node.cmemory_bank or node.temporal_predecessors:
            raise ValueError("Recheck must start without memory or temporal inputs")
    for source, target in edges:
        nodes[source].add_successor(nodes[target])
    # Training traces lack historical aggregation order; keep it fixed here.
    for role in case["roles"]:
        nodes[role].add_successor(decision)
    result = {"edges": edges, "execution": {}, "valid": False, "failed_nodes": []}
    execution = [(r, nodes[r]) for r in _topological_order(case["roles"], edges)]
    for role, node in execution + [("decision", decision)]:
        try:
            await asyncio.to_thread(node.execute, {"task": case["task"]}, temperature=0.)
        except Exception as error:
            result["failed_nodes"].append(role)
            result["error_type"] = type(error).__name__
            return result
        result["execution"][role] = execution_snapshot(node)
        if (getattr(node, "last_execution_failed", False) or not node.outputs
                or any(o is None or not str(o).strip() or o == "None" for o in node.outputs)):
            result["failed_nodes"].append(role)
            return result
    answer = decision_answer(decision.outputs)
    result.update(answer=answer, correct_answer=case["correct_answer"], valid=bool(answer),
                  is_correct=(answer == case["correct_answer"]) if answer else None)
    return result


def summarize(state):
    summary = {}
    for key, case in state["config"]["cases"].items():
        arms = state["results"].get(key, {})
        variants = []
        for index, edges in enumerate(case["variants"]):
            runs = [arms[f"{r}:{index}"] for r in range(2) if f"{r}:{index}" in arms]
            valid = [run for run in runs if run["valid"]]
            variants.append({
                "edges": edges, "completed": len(runs), "valid": len(valid),
                "answers": [run["answer"] for run in valid],
                "correct": sum(run["is_correct"] for run in valid),
                "within_topology_answer_variation": len({run["answer"] for run in valid}) > 1,
            })
        summary[key] = {"kind": case["kind"], "variants": variants}
    return summary


async def run_recheck(state, output):
    from PrePrune.utils.globals import Cost, PromptTokens, CompletionTokens

    counters = (Cost.instance(), PromptTokens.instance(), CompletionTokens.instance())
    for key, repeat, variant in schedule(state["config"]["cases"]):
        arms = state["results"].setdefault(key, {})
        arm_id = f"{repeat}:{variant}"
        if arm_id in arms:
            if not arms[arm_id]["valid"]:
                raise RuntimeError("A failed arm is cached; inspect it before spending on retries")
            print(f"[CACHE HIT] {key} {arm_id}")
            continue
        case = state["config"]["cases"][key]
        before = [counter.value for counter in counters]
        start = time.perf_counter()
        arm = await execute_arm(case, case["variants"][variant])
        arm["seconds"] = time.perf_counter() - start
        arm["usage"] = dict(zip(("cost", "prompt_tokens", "completion_tokens"),
                                [counter.value - value for counter, value in zip(counters, before)]))
        arms[arm_id] = arm
        state["summary"] = summarize(state)
        save_state(output, state)
        print(f"[RECHECK] {key} {arm_id} valid={arm['valid']} answer={arm.get('answer')} "
              f"correct={arm.get('is_correct')} cost={arm['usage']['cost']:.6f}")
        if not arm["valid"]:
            raise RuntimeError("Invalid execution saved; stopping without automatic repeat")
    print(json.dumps(state["summary"], ensure_ascii=False, indent=2))
    print(f"[SAVED] {output.resolve()}")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-file", type=Path, required=True)
    parser.add_argument("--start-time", required=True)
    parser.add_argument("--end-time", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Read schema only; VGAE is not executed or trained")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.start_time > args.end_time or args.output.resolve() in {
        args.trace_file.resolve(), args.checkpoint.resolve()
    }:
        raise ValueError("Invalid time range or output path")
    import torch
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    schema = checkpoint["schema"]
    if (schema["memory_scope"] != "none" or schema["domain"] != "mmlupro"
            or checkpoint.get("training_objective") != "same_task_graph_policy_loo_v1"):
        raise ValueError("Expected memory-free MMLU-Pro graph-policy checkpoint")
    cases = select_cases(args.trace_file, args.start_time, args.end_time, schema["roles"])
    root = Path(__file__).resolve().parents[1]
    sources = ["ExperimentDy/recheck_graph_policy_cases.py", "ExperimentDy/confirm_cached_interventions.py",
               "ExperimentDy/online_edge_replay.py", "PrePrune/graph/node.py",
               "PrePrune/agents/analyze_agent.py", "PrePrune/agents/final_decision.py",
               "PrePrune/prompt/mmlupro_prompt_set.py", "PrePrune/llm/gpt_chat.py",
               "PrePrune/llm/model_names.py"]
    config = {"protocol": "fixed_topology_full_rollout_recheck_v1", "cases": cases,
              "llm_name": "qwen-plus", "temperature": 0., "memory": "none", "repeats": 2,
              "sources": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sources}}
    state = {"config": config, "results": {}}
    if args.output.exists():
        state = json.loads(args.output.read_text(encoding="utf-8"))
        if state["config"] != config:
            raise ValueError("Inputs or implementation changed; use a new output path")
    for key, case in cases.items():
        print(f"[CASE] {key} {case['kind']} roles={case['roles']} variants={case['variants']}")
    pending = sum(f"{r}:{v}" not in state["results"].get(k, {}) for k, r, v in schedule(cases))
    print(f"[PLAN] 6 fixed full rollouts total; {pending} pending; normally {pending * 3} LLM calls")
    print("[NOTE] Fresh full rollouts, not exact historical replay; fixed aggregation order; no memory writes")
    print("[NOTE] Two repeats per topology are diagnostic only; do not infer significance or generalization")
    if args.dry_run:
        print("[DRY RUN] No LLM calls or output writes")
        return
    await run_recheck(state, args.output)


if __name__ == "__main__":
    asyncio.run(main())
