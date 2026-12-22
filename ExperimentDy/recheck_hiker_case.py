"""Three fixed-topology versus no-communication repeats of the hiker case."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import time

from ExperimentDy.confirm_cached_interventions import save_state
from ExperimentDy.online_edge_replay import _topological_order
from ExperimentDy.recheck_graph_policy_cases import execute_arm, fingerprint


def load_case(trace_file, timestamp):
    rows = []
    with trace_file.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if (row.get("phase") == "eval_agent_selection" and row["timestamp"] == timestamp
                    and row["task"].startswith("A hiker was enjoying")):
                rows.append(row)
    if len(rows) != 1:
        raise ValueError("Expected exactly one hiker reference at the supplied timestamp")
    row = rows[0]
    roles = ["Lawyer", "Economist", "Philosopher"]
    if (row["domain"] != "mmlupro" or set(row["selected_agents"]) != set(roles)
            or len(row["selected_agents"]) != 3 or row["extra"]["memory_scope"] != "none"
            or row["extra"]["num_rounds"] != 1):
        raise ValueError("Reference must be the memory-free, single-round three-agent case")
    edges = [[e["source_role"], e["target_role"]] for e in row["executed_edges"]]
    if len(edges) != 3 or len({tuple(e) for e in edges}) != 3:
        raise ValueError("Expected three distinct reference edges")
    _topological_order(roles, edges)
    node_ids = {}
    for edge in row["executed_edges"]:
        for side in ("source", "target"):
            role, node_id = edge[f"{side}_role"], edge[f"{side}_id"]
            if role in node_ids and node_ids[role] != node_id:
                raise ValueError("Inconsistent reference node IDs")
            node_ids[role] = node_id
    if set(node_ids) != set(roles) or len(set(node_ids.values())) != 3:
        raise ValueError("Incomplete or duplicate node IDs")
    return {"task": row["task"], "correct_answer": row["correct_answer"],
            "roles": roles, "node_ids": node_ids, "edges": edges,
            "source_hash": fingerprint(row)}


def schedule():
    for repeat in range(3):
        for mode in (("vgae", "no_comm") if repeat % 2 == 0 else ("no_comm", "vgae")):
            yield repeat, mode


def summarize(results):
    summary = {}
    for mode in ("vgae", "no_comm"):
        runs = [results[f"{r}:{mode}"] for r in range(3) if f"{r}:{mode}" in results]
        valid = [run for run in runs if run["valid"]]
        summary[mode] = {"completed": len(runs), "valid": len(valid),
                         "answers": [run["answer"] for run in valid],
                         "correct": sum(run["is_correct"] for run in valid),
                         "cost": sum(run["usage"]["cost"] for run in runs)}
    return summary


async def run(state, output):
    from PrePrune.utils.globals import Cost, PromptTokens, CompletionTokens

    counters = (Cost.instance(), PromptTokens.instance(), CompletionTokens.instance())
    case = state["config"]["case"]
    for repeat, mode in schedule():
        key = f"{repeat}:{mode}"
        if key in state["results"]:
            if not state["results"][key]["valid"]:
                raise RuntimeError("A failed execution is saved; inspect it before retrying")
            print(f"[CACHE HIT] {key}")
            continue
        before = [counter.value for counter in counters]
        start = time.perf_counter()
        arm = await execute_arm(case, case["edges"] if mode == "vgae" else [])
        arm["seconds"] = time.perf_counter() - start
        arm["usage"] = dict(zip(("cost", "prompt_tokens", "completion_tokens"),
                                [counter.value - value for counter, value in zip(counters, before)]))
        state["results"][key] = arm
        state["summary"] = summarize(state["results"])
        save_state(output, state)
        print(f"[HIKER] {key} valid={arm['valid']} answer={arm.get('answer')} "
              f"correct={arm.get('is_correct')} cost={arm['usage']['cost']:.6f}")
        if not arm["valid"]:
            raise RuntimeError("Invalid execution saved; stopping without extra retries")
    print(json.dumps(state["summary"], indent=2))
    print(f"[SAVED] {output.resolve()}")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-file", type=Path, required=True)
    parser.add_argument("--trace-time", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output.resolve() == args.trace_file.resolve():
        raise ValueError("Output must not overwrite the source trace")
    case = load_case(args.trace_file, args.trace_time)
    root = Path(__file__).resolve().parents[1]
    sources = ["ExperimentDy/recheck_hiker_case.py", "ExperimentDy/recheck_graph_policy_cases.py",
               "ExperimentDy/confirm_cached_interventions.py", "ExperimentDy/online_edge_replay.py",
               "PrePrune/graph/node.py", "PrePrune/agents/analyze_agent.py",
               "PrePrune/agents/final_decision.py", "PrePrune/prompt/mmlupro_prompt_set.py",
               "PrePrune/llm/gpt_chat.py", "PrePrune/llm/model_names.py"]
    config = {"protocol": "hiker_fixed_topology_vs_independent_v1", "case": case,
              "llm_name": "qwen-plus", "temperature": 0., "memory": "none", "repeats": 3,
              "sources": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sources}}
    state = {"config": config, "results": {}}
    if args.output.exists():
        state = json.loads(args.output.read_text(encoding="utf-8"))
        if state["config"] != config:
            raise ValueError("Inputs or code changed; use a new output path")
    pending = sum(f"{r}:{m}" not in state["results"] for r, m in schedule())
    print(f"[PLAN] Roles/order={case['roles']}; VGAE edges={case['edges']}; control edges=[]")
    print(f"[PLAN] Six full executions total; {pending} pending; normally {pending * 4} LLM calls")
    print("[NOTE] Fixed qwen-plus, temperature 0, no memory or training; no new graph sampling")
    print("[NOTE] Fresh runs with fixed input order, not exact historical prompt replay; diagnostic only")
    if args.dry_run:
        print("[DRY RUN] No LLM calls or output writes")
        return
    await run(state, args.output)


if __name__ == "__main__":
    asyncio.run(main())
