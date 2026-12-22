"""Cache paired, memory-free communication experiments on training tasks only."""

import argparse
import asyncio
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from ExperimentDy.agent_selection_adapter import MMLUAgentSelector
from ExperimentDy.mmlupro_splits import DEFAULT_MANIFEST, ROOT, load_split
from ExperimentDy.train_mmlu_vgae import _evaluate_dataset_answer
from AgentSelection.dataset_config import build_agent_specs
from PrePrune.graph.vgae_graph import Graph
from PrePrune.utils.globals import Cost, PromptTokens, CompletionTokens
from PrePrune.utils.topology_trace import extract_executed_edges
from PrePrune.utils.answer_contract import ANSWER_CONTRACT, parse_final_answer
import PrePrune.agents.analyze_agent  # noqa: F401
import PrePrune.llm.gpt_chat  # noqa: F401
import PrePrune.prompt.mmlupro_prompt_set  # noqa: F401


def save_cache(path, cache):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def fixed_edges(roles, mode):
    if mode == "independent":
        return []
    return [[source, target] for i, source in enumerate(roles) for target in roles[i + 1:]]


def execution_snapshot(graph, roles):
    def snapshot(node):
        return copy.deepcopy({
            "node_id": node.id,
            "role": node.role,
            "prompt": getattr(node, "last_prompt", None),
            "outputs": node.outputs,
        })

    return {
        "agents": [snapshot(node) for node in graph.nodes.values() if node.role in roles],
        "decision": snapshot(graph.decision_node),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-model-dir", required=True, type=Path)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--per-category", type=int, default=2)
    parser.add_argument("--question-ids", type=int, nargs="+",
                        help="Only collect these training question IDs from the balanced subset.")
    parser.add_argument("--max-agents", type=int, default=3)
    parser.add_argument("--llm-name", default="qwen-plus")
    parser.add_argument("--independent-only", action="store_true")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "result/communication/mmlupro_train_pairs.json")
    args = parser.parse_args()
    if args.per_category < 1 or args.max_agents < 1:
        parser.error("per-category and max-agents must be positive")
    return args


async def main():
    args = parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    dataset = load_split("train", args.split_manifest)
    if dataset._total_df.groupby("category").size().min() < args.per_category:
        raise ValueError("Not enough training questions in every category")
    records = dataset._total_df.groupby("category", sort=True).head(args.per_category)
    if args.question_ids is not None:
        missing = set(args.question_ids) - set(records.question_id)
        if missing:
            raise ValueError(f"Question IDs outside the selected training subset: {sorted(missing)}")
        records = records[records.question_id.isin(args.question_ids)]
    _, specs = build_agent_specs("mmlupro")
    fingerprints = {}
    files = list(args.selection_model_dir.rglob("*"))
    files.append(ROOT / "models/agent_selection/capability_mmlupro.pkl")
    for path in files:
        if path.is_file():
            fingerprints[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    config = {
        "version": 1, "manifest": dataset.manifest_hash, "split": "train",
        "question_ids": [int(qid) for qid in records.question_id],
        "models": fingerprints, "llm_name": args.llm_name,
        "max_agents": args.max_agents, "f2_weight": 0.5, "min_gain": 0.03,
        "temperature": 0.0, "rounds": 1, "memory": "none",
        "role_order": [spec.name for spec in specs],
        "answer_contract": ANSWER_CONTRACT,
        "independent_only": args.independent_only,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache = {"config": config, "tasks": {}}
    if args.output.exists():
        cache = json.loads(args.output.read_text(encoding="utf-8"))
        if cache["config"] != config:
            raise ValueError("Cache configuration changed; use a different --output file")
    save_cache(args.output, cache)
    selector = MMLUAgentSelector(args.selection_model_dir, max_agents=args.max_agents,
                               dataset="mmlupro", max_concurrency=1)
    graph = Graph(domain="mmlupro", llm_name=args.llm_name,
                  agent_names=["AnalyzeAgent"] * len(specs), decision_method="FinalRefer",
                  node_kwargs=[{"role": spec.name} for spec in specs], memory_scope="none")
    graph.vgae.eval()
    for _, record in records.iterrows():
        key = str(int(record.question_id))
        inputs = dataset.record_to_input(record)
        if key not in cache["tasks"]:
            agents, scores, _ = await selector([inputs["task"]], "mmlupro")
            roles = agents[inputs["task"]]
            if not roles:
                raise RuntimeError(f"No agents selected for {key}")
            cache["tasks"][key] = {
                "task": inputs["task"], "category": str(record.category),
                "roles": roles, "scores": scores[inputs["task"]], "results": {},
            }
            save_cache(args.output, cache)
        entry = cache["tasks"][key]
        # Follow the runtime's global role order, not compatibility ranking.
        ordered = [spec.name for spec in specs if spec.name in entry["roles"]]
        for mode in (("independent",) if args.independent_only else ("independent", "dag")):
            if mode in entry["results"]:
                print(f"[CACHE HIT] question={key} mode={mode}")
                if "execution" not in entry["results"][mode]:
                    print("[TRACE UNAVAILABLE] Historical prompts were not saved; no automatic rerun.")
                continue
            run = copy.deepcopy(graph)
            counters = (Cost.instance(), PromptTokens.instance(), CompletionTokens.instance())
            before = [counter.value for counter in counters]
            start = time.perf_counter()
            with torch.no_grad():
                raw, _, _ = await run.node_run(
                    inputs, entry["roles"], 1, threshold=None,
                    agent_scores=entry["scores"], fixed_edge_roles=fixed_edges(ordered, mode),
                    update_memory=False, llm_temperature=0.0,
                )
            if getattr(run, "last_execution_failures", []):
                raise RuntimeError(f"Execution failed for {key}/{mode}; rerun to retry this arm")
            for node in run.nodes.values():
                if node.role in entry["roles"] and (not node.outputs or not parse_final_answer(node.outputs[0])):
                    raise RuntimeError(f"Invalid FINAL_ANSWER format for {key}/{node.role}; arm not cached")
            answer, expected, correct = _evaluate_dataset_answer(
                dataset, raw, record, dataset.record_to_target_answer(record))
            if not answer or answer not in list("ABCDEFGHIJ"):
                raise RuntimeError(f"Invalid answer for {key}/{mode}: {answer!r}; not cached")
            edges = extract_executed_edges(run, entry["roles"])
            actual = {(edge["source_role"], edge["target_role"]) for edge in edges}
            if actual != {tuple(edge) for edge in fixed_edges(ordered, mode)}:
                raise RuntimeError("Executed topology does not match fixed baseline")
            entry["results"][mode] = {
                "answer": answer, "correct_answer": expected, "is_correct": bool(correct),
                "raw_answer": raw, "executed_edges": edges,
                "execution": execution_snapshot(run, entry["roles"]),
                "seconds": time.perf_counter() - start,
                "cost": counters[0].value - before[0],
                "prompt_tokens": counters[1].value - before[1],
                "completion_tokens": counters[2].value - before[2],
            }
            save_cache(args.output, cache)
            print(f"[SAVED] question={key} mode={mode} correct={correct} edges={len(edges)}")
    if args.independent_only:
        print(f"[INDEPENDENT] tasks={len(cache['tasks'])}")
        return
    pairs = [entry["results"] for entry in cache["tasks"].values()]
    improved = sum(not p["independent"]["is_correct"] and p["dag"]["is_correct"] for p in pairs)
    harmed = sum(p["independent"]["is_correct"] and not p["dag"]["is_correct"] for p in pairs)
    print(f"[PAIRED] tasks={len(pairs)} improved={improved} harmed={harmed} unchanged={len(pairs)-improved-harmed}")
    print(f"[CACHE] {args.output.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())
