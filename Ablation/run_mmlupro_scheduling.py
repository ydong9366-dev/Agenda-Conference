"""Prepare frozen MMLU-Pro graphs, then compare three execution schedules."""

import argparse
import asyncio
import copy
import hashlib
import json
from pathlib import Path
import sys
import time


def settings_diff(expected, actual, schedule):
    expected, actual = dict(expected), dict(actual)
    default_capability = Path(__file__).resolve().parents[1] / "models/agent_selection/capability_mmlupro.pkl"
    for settings in (expected, actual):
        path = settings.get("capability_model")
        if path is not None or default_capability.exists():
            settings["capability_model"] = str(Path(path or default_capability).resolve())
    ignored = {"llm_concurrency"} if schedule == "serial" else set()
    return {key: (expected.get(key), actual.get(key))
            for key in sorted(set(expected) | set(actual))
            if key not in ignored and expected.get(key) != actual.get(key)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", choices=["serial", "layered", "dependency"], default="dependency")
    parser.add_argument("--plan", type=Path, required=True, help="Frozen graph JSON shared by all runs")
    parser.add_argument("--prepare-only", action="store_true", help="Create graphs without LLM answer calls")
    parser.add_argument("--validate-only", action="store_true", help="Check frozen plan without LLM answer calls")
    parser.add_argument("--output", type=Path, help="Unique JSON report path for this run")
    args, remaining = parser.parse_known_args()
    if args.prepare_only and args.plan.exists():
        parser.error("Plan exists; choose a new path to preserve frozen graphs")
    if args.prepare_only and args.validate_only:
        parser.error("Choose only one of --prepare-only and --validate-only")
    if not args.prepare_only and (not args.plan.exists() or (args.output is None and not args.validate_only)):
        parser.error("Evaluation requires an existing --plan and a new --output")
    if args.output and args.output.exists():
        parser.error("Output exists; choose a new path for each repeat")

    import torch
    import ExperimentDy.run_mmlupro_agent_selection as baseline
    import ExperimentDy.evaluate_mmlu as evaluator
    from Ablation.scheduling_graph import SchedulingGraph
    from PrePrune.utils.globals import PromptTokens, CompletionTokens, Cost

    sys.argv = [sys.argv[0], *remaining]
    original_parse = baseline.parse_args
    config = None

    def parse_args():
        nonlocal config
        config = original_parse()
        if (config.batch_size != 1 or config.num_rounds != 1
                or config.memory_scope != "none" or config.optimized_temporal
                or not config.optimized_spatial or not config.load_model):
            raise ValueError("Use batch-size=1, num-rounds=1, memory-scope=none, "
                             "optimized-spatial, load-model and no temporal optimization")
        return config

    async def evaluate(**kwargs):
        dataset, graph = kwargs["dataset"], kwargs["graph"]
        tasks = [dataset.record_to_input(record)["task"] for record in dataset]
        settings = vars(config).copy()
        # These affect diagnostics/model loading, not the frozen experiment.
        settings.pop("selection_concurrency", None)
        settings.pop("selection_device", None)
        settings["checkpoint_sha256"] = hashlib.sha256(Path(config.load_model).read_bytes()).hexdigest()
        settings["manifest_hash"] = graph.data_manifest_hash
        if args.prepare_only:
            selected, scores, _ = await kwargs["agent_selector"](tasks, "mmlupro")
            graph.vgae.eval()
            rows = []
            threshold = evaluator._resolve_edge_threshold(config.density_threshold, config.edge_score_range)
            for task in tasks:
                candidate = copy.deepcopy(graph)
                with torch.no_grad():
                    candidate.generate_spatial_logits(task, selected[task], scores[task])
                    candidate.construct_spatial_connection(task, selected[task], threshold=threshold)
                roles = selected[task]
                edges = [[node.role, successor.role] for node in candidate.nodes.values()
                         if node.role in roles for successor in node.spatial_successors
                         if successor.role in roles]
                rows.append({"task": task, "roles": roles, "scores": scores[task], "edges": edges})
            args.plan.parent.mkdir(parents=True, exist_ok=True)
            with args.plan.open("x", encoding="utf-8") as file:
                json.dump({"settings": settings, "tasks": rows}, file, ensure_ascii=False, indent=2)
            print(f"[Scheduling] Prepared {len(rows)} frozen graphs: {args.plan}")
            return None

        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        plan_settings = plan["settings"]
        # Scheduler-specific concurrency is deliberately allowed to differ;
        # the schedule itself controls node serialization and the evaluator
        # requires batch-size=1. All graph/data/model settings must match.
        setting_diff = settings_diff(plan_settings, settings, args.schedule)
        plan_tasks = [row["task"] for row in plan["tasks"]]
        if setting_diff or tasks != plan_tasks:
            details = f" settings={setting_diff!r}"
            if tasks != plan_tasks:
                details += f" question_order_matches={tasks == plan_tasks}"
            raise ValueError("Frozen plan mismatch; regenerate or use identical "
                             "data/model/threshold arguments." + details)
        if args.validate_only:
            print(f"[Scheduling] Validated {len(tasks)} tasks for {args.schedule}; no answer calls made")
            return None
        frozen = {row["task"]: row for row in plan["tasks"]}
        SchedulingGraph.frozen_tasks = frozen
        SchedulingGraph.scheduling_mode = args.schedule
        graph.__class__ = SchedulingGraph

        async def selector(requested, domain):
            return ({t: frozen[t]["roles"] for t in requested},
                    {t: frozen[t]["scores"] for t in requested},
                    sorted({role for t in requested for role in frozen[t]["roles"]}))

        kwargs["agent_selector"] = selector
        records = []
        original_trace = evaluator.log_topology_trace

        def trace(**row):
            records.append(row)
            original_trace(**row)

        evaluator.log_topology_trace = trace
        counters = [PromptTokens.instance(), CompletionTokens.instance(), Cost.instance()]
        before = [counter.value for counter in counters]
        started = time.perf_counter()
        try:
            accuracy = await evaluator.evaluate(**kwargs)
        finally:
            evaluator.log_topology_trace = original_trace
        elapsed = time.perf_counter() - started
        durations = sorted(row["extra"]["task_elapsed_s"] for row in records)
        report = {
            "schedule": args.schedule, "settings": settings,
            "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
            "expected_tasks": len(tasks), "recorded_tasks": len(records),
            "missing_tasks": [t for t in tasks if t not in {r["task"] for r in records}],
            "accuracy": accuracy, "evaluation_elapsed_s": elapsed,
            "mean_task_s": sum(durations) / len(durations) if durations else None,
            "p95_task_s": durations[max(0, __import__('math').ceil(.95 * len(durations)) - 1)] if durations else None,
            "prompt_tokens": counters[0].value - before[0],
            "completion_tokens": counters[1].value - before[1],
            "cost": counters[2].value - before[2],
            "tasks": [{"task": r["task"], "is_correct": r["is_correct"],
                       "answer": r["answer"], "executed_edges": r["executed_edges"],
                       **r["extra"]} for r in records],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
        print(f"[Scheduling] {args.schedule}: accuracy={accuracy:.4f}, "
              f"mean={report['mean_task_s']}, p95={report['p95_task_s']}, output={args.output}")
        return accuracy

    baseline.parse_args = parse_args
    baseline.evaluate = evaluate
    asyncio.run(baseline.main())


if __name__ == "__main__":
    main()
