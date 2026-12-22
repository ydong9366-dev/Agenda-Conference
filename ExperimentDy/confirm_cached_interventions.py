"""Confirm saved MMLU-Pro nonzero local interventions without retraining VGAE."""

import argparse
import asyncio
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from ExperimentDy.online_edge_replay import confirm_intervention
from PrePrune.utils.answer_contract import parse_final_answer


def decision_answer(outputs):
    if not isinstance(outputs, list) or len(outputs) != 1:
        return ""
    text = str(outputs[0]).strip()
    return text if text in list("ABCDEFGHIJ") else parse_final_answer(text)


def select_cases(trace_file, start, end):
    cases = {}
    for line in trace_file.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not start <= row["timestamp"] <= end or row.get("phase") != "train_vgae_iterative":
            continue
        if row["domain"] != "mmlupro" or row["extra"].get("intervention_protocol") != "local_add_remove_v1":
            raise ValueError("Expected MMLU-Pro local replay traces")
        if row["extra"]["num_rounds"] != 1:
            raise ValueError("Only single-round traces can be confirmed")
        for effect in row["extra"]["communication_values"]:
            if effect.get("invalid_execution") or effect.get("delta") not in (-1, 1):
                continue
            if effect.get("confirmation") is not None:
                continue
            replay = effect["replay"]
            base = decision_answer(replay["baseline_execution"]["decision"]["outputs"])
            changed = decision_answer(replay["answer"])
            if not base or not changed:
                raise ValueError("Cannot confirm a malformed original decision")
            truth = row["correct_answer"]
            delta = int(base == truth) - int(changed == truth)
            if effect["operation"] == "add":
                delta = -delta
            if delta != effect["delta"] or base != row["answer"]:
                raise ValueError("Saved answers and initial delta disagree")
            case = {"trace": row, "effect": effect}
            key = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()
            cases[key] = case
    if not cases:
        raise ValueError("No unconfirmed nonzero cases in this time window")
    return cases


def restore_graphs(case, llm_name):
    from PrePrune.agents.analyze_agent import AnalyzeAgent
    from PrePrune.agents.final_decision import FinalRefer
    import PrePrune.llm.gpt_chat  # noqa: F401
    import PrePrune.prompt.mmlupro_prompt_set  # noqa: F401

    row, effect = case["trace"], case["effect"]
    replay = effect["replay"]
    snapshots = replay["baseline_execution"]
    roles = row["selected_agents"]
    if set(snapshots) != set(roles) | {"decision"}:
        raise ValueError("Incomplete baseline snapshots")
    nodes = {r: AnalyzeAgent(id=snapshots[r]["node_id"], role=r, domain="mmlupro", llm_name=llm_name)
             for r in roles}
    decision = FinalRefer(id=snapshots["decision"]["node_id"], domain="mmlupro", llm_name=llm_name)
    all_nodes = {**nodes, "decision": decision}
    by_id = {n.id: n for n in nodes.values()}
    for role, node in all_nodes.items():
        snap = snapshots[role]
        if snap["prompt"]["temporal_info"]:
            raise ValueError("Temporal replay is unsupported")
        node.outputs = copy.deepcopy(snap["outputs"])
        node.last_prompt = copy.deepcopy(snap["prompt"])
        if role != "decision":
            memory = replay["memory_before"][role]
            node.memory_bank = copy.deepcopy(memory["IMemory"])
            node.cmemory_bank = copy.deepcopy(memory["CMemory"])
        for pred_id in snap["prompt"]["spatial_info"]:
            by_id[pred_id].add_successor(node)
    edges = {(r, n.role) for r, node in nodes.items() for n in node.spatial_successors if n is not decision}
    expected = {(e["source_role"], e["target_role"]) for e in row["executed_edges"]}
    if edges != expected:
        raise ValueError("Saved topology and prompt predecessors disagree")
    # Regenerate prompts using a stubbed LLM before permitting any paid call.
    for role, node in all_nodes.items():
        saved = snapshots[role]
        client = node.llm
        node.llm = SimpleNamespace(gen=lambda *a, **kw: copy.deepcopy(saved["outputs"]))
        try:
            node.execute({"task": row["task"]}, temperature=0.)
        finally:
            node.llm = client
        if node.last_prompt != saved["prompt"]:
            raise ValueError(f"Prompt or input changed for {role}; do not pool protocols")
    graph = SimpleNamespace(nodes={n.id: n for n in nodes.values()}, decision_node=decision, vgae=None)
    return copy.deepcopy(graph), graph


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-file", type=Path, required=True)
    parser.add_argument("--start-time", required=True, help="Inclusive local ISO timestamp")
    parser.add_argument("--end-time", required=True, help="Inclusive local ISO timestamp")
    parser.add_argument("--llm-name", required=True)
    parser.add_argument("--llm-temperature", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output.resolve() == args.trace_file.resolve():
        raise ValueError("Output must not overwrite the trace")
    if not 0 <= args.llm_temperature <= 2 or args.start_time > args.end_time:
        raise ValueError("Invalid temperature or time range")
    cases = select_cases(args.trace_file, args.start_time, args.end_time)
    for case in cases.values():
        extra = case["trace"]["extra"]
        if extra.get("llm_name", args.llm_name) != args.llm_name or extra.get(
            "llm_temperature", args.llm_temperature
        ) != args.llm_temperature:
            raise ValueError("Model or temperature differs from the saved run")
    root = Path(__file__).resolve().parents[1]
    sources = ["ExperimentDy/confirm_cached_interventions.py", "ExperimentDy/online_edge_replay.py",
               "PrePrune/graph/node.py", "PrePrune/agents/analyze_agent.py",
               "PrePrune/agents/final_decision.py", "PrePrune/prompt/mmlupro_prompt_set.py"]
    identity = {"protocol": "single_paired_local_confirmation_v1", "case_ids": sorted(cases),
                "llm_name": args.llm_name, "temperature": args.llm_temperature,
                "sources": {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sources}}
    state = {"config": identity, "cases": {}}
    if args.output.exists():
        state = json.loads(args.output.read_text(encoding="utf-8"))
        if state["config"] != identity:
            raise ValueError("Confirmation inputs or code changed; use a different output file")
    for key, case in cases.items():
        e = case["effect"]
        print(f"[CASE] {key[:12]} {e['source_role']}->{e['target_role']} initial_delta={e['delta']}")
    print(f"[PLAN] {len(cases)} cases; two local arms per case; not VGAE training")
    if any("llm_name" not in c["trace"]["extra"] for c in cases.values()):
        print("[NOTE] Old trace lacks model metadata; supplied model/temperature must match the original run.")
    if args.dry_run:
        print("[DRY RUN] No LLM calls or output writes")
        return

    from PrePrune.utils.globals import Cost, PromptTokens, CompletionTokens
    counters = (Cost.instance(), PromptTokens.instance(), CompletionTokens.instance())
    save_state(args.output, state)
    for key, case in cases.items():
        entry = state["cases"].setdefault(key, {"source": case, "arms": {}})
        if "result" in entry:
            print(f"[CACHE HIT] {key[:12]} {entry['result']['status']}")
            continue
        pre, baseline = restore_graphs(case, args.llm_name)
        before = [c.value for c in counters]

        def save_arm(name, arm):
            nonlocal before
            after = [c.value for c in counters]
            arm["usage"] = dict(zip(("cost", "prompt_tokens", "completion_tokens"),
                                    [a - b for a, b in zip(after, before)]))
            before = after
            save_state(args.output, state)

        row, effect = case["trace"], case["effect"]
        def evaluate(raw):
            answer = decision_answer(raw)
            return float(answer == row["correct_answer"]) if answer else None

        result = await confirm_intervention(
            pre, baseline, {"task": row["task"]}, row["selected_agents"],
            (effect["source_role"], effect["target_role"]), args.llm_temperature,
            effect["delta"], evaluate, arms=entry["arms"], save_arm=save_arm,
        )
        entry["result"] = {k: v for k, v in result.items() if k != "arms"}
        save_state(args.output, state)
        print(f"[CONFIRM] {key[:12]} status={result['status']} repeat_delta={result['delta']}")
    print(f"[SAVED] {args.output.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())
