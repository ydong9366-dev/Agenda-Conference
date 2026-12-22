"""Train/evaluate MemoryArena VGAE against the official environment adapter.

Sample independent full task-group trajectories, with isolated memory per sample.
Optimize leave-one-out group-return REINFORCE; no answer-based memory selection.
"""

import argparse
import asyncio
import copy
import hashlib
import json
import math
import random
import time
import uuid
from time import perf_counter
from pathlib import Path

from ExperimentDy.memoryarena_data import ROOT, RAW, MANIFEST, digest, load_manifest, session_prompt
from ExperimentDy.memoryarena_metrics import capture_usage, summarize, print_evaluation_summary


class EnvironmentClient:
    def __init__(self, url, timeout=300, reconnect_attempts=20):
        import requests
        self.session = requests.Session()
        self.url, self.timeout = url.rstrip("/"), timeout
        self.reconnect_attempts = reconnect_attempts
        self.instance = None

    def health(self):
        response = self.session.get(self.url + "/health", timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        if not data.get("ready"):
            raise RuntimeError("Official environment is not ready")
        self.instance = data.pop("instance_id", None)
        self.idempotent = data.pop("idempotent_requests", False)
        return data

    def call(self, path, **body):
        import requests
        headers = {"X-Request-ID": uuid.uuid4().hex}
        if self.instance:
            headers["X-Environment-Instance"] = self.instance
        for attempt in range(self.reconnect_attempts + 1):
            try:
                response = self.session.post(self.url + path, json=body, timeout=self.timeout, headers=headers)
                if response.status_code == 409:
                    raise RuntimeError("Environment restarted or request conflict; rerun with --resume")
                response.raise_for_status()
                return response.json()
            except (requests.ConnectionError, requests.Timeout):
                if not getattr(self, "idempotent", False) or attempt == self.reconnect_attempts:
                    raise
                print(f"Environment connection lost: retry {attempt + 1}/{self.reconnect_attempts} in 5s", flush=True)
                time.sleep(5)


def answer_text(raw):
    while isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else ""
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeError("Empty graph action")
    return raw.strip()


async def rollout_group(template, group, selection, environment, *, max_steps,
                        epsilon, temperature, training=True, ablate_memory=False, edge_threshold=.5,
                        llm_concurrency=None):
    """Never insert targets, reward, or judge feedback into graph input/memory."""
    memory = {}
    llm_semaphore = asyncio.Semaphore(llm_concurrency) if llm_concurrency else None
    rewards, logs, kls, densities, traces = [], [], [], [], []
    for index in range(len(group["record"]["questions"])):
        session_start = perf_counter()
        timing = {"environment": 0.0, "agent": 0.0, "memory": 0.0}
        usage_events = []
        environment_usage_available = True
        success = False
        base = session_prompt(group, index)
        roles, scores = selection[index]
        started = await asyncio.to_thread(environment.call, "/start", group=group, index=index)
        timing["environment"] += perf_counter() - session_start
        sid = started["session_id"]
        transcript = []
        observation = started["observation"]
        reward = 0.0
        completed = False
        node_graph = None
        try:
            for step in range(max_steps):
                # Fresh transient node state per action; only explicit memory persists.
                node_graph = copy.deepcopy(template, {id(template.vgae): template.vgae})
                if template.memory_scope != "none" and not ablate_memory:
                    node_graph.import_memory_state(memory)
                task = (base + "\nEnvironment instructions:\n" + started["instruction"]
                        + "\nCurrent session action history:\n" + json.dumps(transcript, ensure_ascii=False)
                        + "\nCurrent observation:\n" + json.dumps(observation, ensure_ascii=False)
                        + "\nReturn exactly the required next action, with no surrounding text.")
                phase_start = perf_counter()
                with capture_usage() as agent_usage:
                    raw, log_prob, _ = await node_graph.node_run(
                        {"task": task}, roles, 1, threshold=None if training else edge_threshold,
                        agent_scores=scores, sampling_epsilon=epsilon if training else 0,
                        update_memory=False, llm_temperature=temperature, llm_semaphore=llm_semaphore)
                timing["agent"] += perf_counter() - phase_start
                usage_events.extend(agent_usage)
                if node_graph.last_execution_failures:
                    raise RuntimeError(f"Graph execution failed: {node_graph.last_execution_failures}")
                action = answer_text(raw)
                phase_start = perf_counter()
                result = await asyncio.to_thread(environment.call, "/step", session_id=sid, action=action)
                timing["environment"] += perf_counter() - phase_start
                usage_events.extend(result.get("usage", []))
                environment_usage_available &= result.get("usage_available", False)
                # Explicit allowlist. Rewards are used below, never in observation history.
                observation = result["observation"]
                transcript.append({"action": action, "observation": observation})
                active = {n.id for n in node_graph.nodes.values() if n.role in roles}
                edges = sum(s.id in active for n in node_graph.nodes.values() if n.id in active
                            for s in n.spatial_successors)
                densities.append(edges / max(len(active) * (len(active) - 1) / 2, 1))
                logs.append(log_prob)
                kls.append(node_graph.kl_loss)
                if result["done"]:
                    reward = float(result["reward"])
                    if not math.isfinite(reward) or not 0 <= reward <= 1:
                        raise RuntimeError("Invalid environment reward")
                    completed = True
                    success = result.get("metrics", {}).get("success")
                    if success is None and group["subset"] != "bundled_shopping":
                        success = reward == 1.0
                    break
            rewards.append(reward)  # Valid step-budget exhaustion receives zero.
            traces.append({"session_index": index, "reward": reward, "completed": completed, "success": success,
                           "steps": len(transcript), "selected_roles": roles, "trace": transcript})
            if template.memory_scope != "none" and not ablate_memory and node_graph is not None:
                # Record this trajectory's own experience, independent of reward.
                experience = base + "\nObserved session experience:\n" + json.dumps(transcript, ensure_ascii=False)
                phase_start = perf_counter()
                with capture_usage() as memory_usage:
                    for node in node_graph.nodes.values():
                        if node.role in roles:
                            await asyncio.to_thread(
                                node.update_memorybank, experience,
                                node_graph.node_format_json[node.role], persist=False,
                                temperature=temperature)
                timing["memory"] += perf_counter() - phase_start
                usage_events.extend({**event, "category": "memory"} for event in memory_usage)
                memory = node_graph.export_memory_state()
        finally:
            phase_start = perf_counter()
            await asyncio.to_thread(environment.call, "/close", session_id=sid)
            timing["environment"] += perf_counter() - phase_start
        traces[-1].update(elapsed_seconds=perf_counter() - session_start, timing=timing,
                          usage=usage_events, environment_usage_available=environment_usage_available)
    return {"rewards": rewards, "log_probs": logs, "kls": kls,
            "density": sum(densities) / max(len(densities), 1), "sessions": traces}


def trajectory_loss(rollouts, edge_cost, kl_weight):
    import torch
    from ExperimentDy.graph_policy_training import graph_policy_loss
    rewards = [sum(r["rewards"]) / len(r["rewards"]) - edge_cost * r["density"] for r in rollouts]
    logs = [torch.stack([p for p in r["log_probs"] if torch.is_tensor(p)]).sum()
            for r in rollouts]
    policy, advantages = graph_policy_loss(logs, rewards)
    kl = torch.stack([k for r in rollouts for k in r["kls"]]).mean()
    return policy + kl_weight * kl, rewards, advantages.detach().cpu().tolist()


def validate_checkpoint_contract(saved, current, evaluation=False):
    ignored = {"samples", "steps", "seed", "lr", "epsilon", "edge_cost", "kl_weight",
               "group_limit", "epochs"} if evaluation else set()
    if ({k: v for k, v in saved.items() if k not in ignored}
            != {k: v for k, v in current.items() if k not in ignored}):
        raise ValueError("Checkpoint contract changed; use matching training settings")


def validate_selection_manifest(provenance, manifest, roles_hash, selection_manifest=None):
    if provenance["roles_hash"] != roles_hash:
        raise ValueError("Selection model role pool mismatch")
    source = selection_manifest if selection_manifest is not None else manifest
    if provenance["manifest_hash"] != digest(source):
        raise ValueError("Selection model manifest mismatch; provide its original --selection-manifest")
    if source["source_sha256"] != manifest["source_sha256"]:
        raise ValueError("Selection and VGAE data sources differ")
    if not set(manifest["splits"]["train"]).issubset(source["splits"]["train"]):
        raise ValueError("VGAE train groups must be a subset of selection train groups")
    for split in ("validation", "test"):
        if set(manifest["splits"][split]) != set(source["splits"][split]):
            raise ValueError("Selection and VGAE held-out splits must match")


def evaluation_keys(manifest, groups, split, subset_path=None):
    keys = list(manifest["splits"][split])
    if subset_path is None:
        return keys
    subset = json.loads(subset_path.read_text(encoding="utf-8"))
    selected = subset["group_ids"]
    if subset["manifest_hash"] != digest(manifest) or subset["split"] != split:
        raise ValueError("Evaluation subset does not match manifest/split")
    if not selected or len(selected) != len(set(selected)) or not set(selected) <= set(keys):
        raise ValueError("Evaluation subset contains empty, duplicate or non-held-out groups")
    if sum(len(groups[k]["record"]["questions"]) for k in selected) != subset["sessions"]:
        raise ValueError("Evaluation subset session count mismatch")
    return selected


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw-root", type=Path, default=RAW)
    parser.add_argument("--selection-model-dir", type=Path, default=ROOT / "models/agent_selection/memoryarena")
    parser.add_argument("--selection-manifest", type=Path,
                        help="Original selection training manifest when VGAE uses a smaller train subset")
    parser.add_argument("--env-url", default="http://127.0.0.1:8012")
    parser.add_argument("--env-timeout", type=float, default=300)
    parser.add_argument("--llm-concurrency", type=int, help="Maximum simultaneous graph LLM calls")
    parser.add_argument("--memory-scope", choices=["none", "session"], default="session")
    parser.add_argument("--max-agents", type=int, default=4)
    parser.add_argument("--graph-samples", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--edge-cost-weight", type=float, default=.01)
    parser.add_argument("--kl-loss-weight", type=float, default=2e-5)
    parser.add_argument("--epsilon", type=float, default=.1)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-limit", type=int)
    parser.add_argument("--llm-name", default="deepseek-V3.2")
    parser.add_argument("--agent-dataset", default="memoryarena",
                        choices=["memoryarena", "memoryarena_mathphys"],
                        help="Agent pool; use memoryarena_mathphys for math/physics-only training")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--save-model", type=Path, default=ROOT / "models/vgae/memoryarena/model.pth")
    parser.add_argument("--load-model", type=Path)
    parser.add_argument("--resume", action="store_true", help="Resume the save-model checkpoint and select a fresh trace filename")
    parser.add_argument("--reconnect-attempts", type=int, default=20)
    parser.add_argument("--evaluate", choices=["validation", "test"])
    parser.add_argument("--edge-threshold", type=float,
                        help="Evaluation only: inclusive edge probability threshold, 0-1 (default: 0.5)")
    parser.add_argument("--eval-subset", type=Path, help="Fixed evaluation group selection JSON")
    parser.add_argument("--ablate-memory", action="store_true",
                        help="Evaluation only: keep checkpoint dimensions but disable memory reads/writes")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL trace file; never overwrite an old run.")
    parser.add_argument("--check", action="store_true", help="Validate data, selection model provenance and environment only")
    args = parser.parse_args(argv)
    if args.llm_concurrency is not None and args.llm_concurrency < 1:
        parser.error("--llm-concurrency must be positive")
    if args.edge_threshold is not None:
        if not args.evaluate or not 0 <= args.edge_threshold <= 1:
            parser.error("--edge-threshold requires --evaluate and a finite value between 0 and 1")
    else:
        args.edge_threshold = .5
    if args.eval_subset and (not args.evaluate or args.group_limit is not None):
        parser.error("--eval-subset requires --evaluate and cannot combine with --group-limit")
    if args.reconnect_attempts < 0:
        parser.error("reconnect-attempts must be nonnegative")
    if args.resume:
        if args.evaluate or args.load_model:
            parser.error("--resume is for training and cannot be combined with --load-model")
        if args.save_model.exists():
            args.load_model = args.save_model
        if args.output.exists():
            args.output = args.output.with_name(args.output.stem + "_resumed_" + uuid.uuid4().hex[:8] + args.output.suffix)
    if (args.graph_samples < 2 or not 2 <= args.max_agents <= 8 or args.max_steps < 1
            or args.epochs < 1 or (args.group_limit is not None and args.group_limit < 1)):
        parser.error("Need >=2 samples, 2-8 agents, positive steps/epochs/group-limit")
    if (not 0 <= args.epsilon < 1 or not 0 <= args.temperature <= 2
            or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.edge_cost_weight) or args.edge_cost_weight < 0
            or not math.isfinite(args.kl_loss_weight) or args.kl_loss_weight < 0):
        parser.error("Invalid learning rate, epsilon, temperature, or loss weights")
    if args.evaluate and not args.load_model:
        parser.error("Evaluation requires --load-model")
    if args.ablate_memory and not args.evaluate:
        parser.error("--ablate-memory requires --evaluate")
    return args


async def main(argv=None):
    args = parse_args(argv)
    manifest, groups = load_manifest(args.manifest, args.raw_root)
    keys = evaluation_keys(manifest, groups, args.evaluate or "train", args.eval_subset)
    from AgentSelection.dataset_config import build_agent_specs
    _, specs = build_agent_specs(args.agent_dataset)
    provenance = json.loads((args.selection_model_dir / "memoryarena_provenance.json").read_text())
    selection_manifest = (load_manifest(args.selection_manifest, args.raw_root)[0]
                          if args.selection_manifest else None)
    validate_selection_manifest(provenance, manifest, digest([a.__dict__ for a in specs]),
                                selection_manifest)
    artifacts = {}
    for filename in ("model.pt", "preprocessor.pkl", "capability_memoryarena.pkl"):
        if not (args.selection_model_dir / filename).is_file():
            raise FileNotFoundError(args.selection_model_dir / filename)
        artifacts[filename] = hashlib.sha256((args.selection_model_dir / filename).read_bytes()).hexdigest()
    environment = EnvironmentClient(args.env_url, args.env_timeout, args.reconnect_attempts)
    health = environment.health()
    if args.check:
        print(json.dumps({"data": "ok", "selection": "ok", "environment": health}))
        return
    if args.output.exists():
        raise FileExistsError(f"Use a new output file: {args.output}")
    if args.save_model.exists() and not args.evaluate and args.load_model != args.save_model:
        raise FileExistsError("Use --load-model to resume or choose a new --save-model")

    import numpy as np
    import torch
    from ExperimentDy.agent_selection_adapter import MMLUAgentSelector
    from PrePrune.graph.vgae_graph import Graph
    from PrePrune.llm.model_names import DEFAULT_MODEL_NAME
    import PrePrune.agents.analyze_agent
    from dotenv import load_dotenv
    load_dotenv(ROOT / "template.env", override=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    selector = MMLUAgentSelector(
        args.selection_model_dir, max_agents=args.max_agents, device=args.device,
        capability_model=args.selection_model_dir / "capability_memoryarena.pkl",
        dataset=args.agent_dataset, min_gain=0)
    graph = Graph(domain=args.agent_dataset, llm_name=args.llm_name or DEFAULT_MODEL_NAME,
                  agent_names=["AnalyzeAgent"] * len(specs), decision_method="FinalRefer",
                  optimized_spatial=True, optimized_temporal=False,
                  memory_scope=args.memory_scope,
                  node_kwargs=[{"role": a.name} for a in specs])
    optimizer = torch.optim.Adam(graph.vgae.parameters(), lr=args.lr, weight_decay=1e-5)
    # Resume contract intentionally records the full training schedule and environment identity.
    contract = {"objective": "memoryarena_group_policy_loo_v1", "manifest": digest(manifest),
                "selection": provenance, "selection_artifacts": artifacts,
                "environment": health, "memory": args.memory_scope,
                "roles": [s.name for s in specs], "llm": graph.llm_name,
                "samples": args.graph_samples, "steps": args.max_steps,
                "max_agents": args.max_agents, "seed": args.seed, "lr": args.lr,
                "epsilon": args.epsilon, "temperature": args.temperature,
                "edge_cost": args.edge_cost_weight, "kl_weight": args.kl_loss_weight,
                "group_limit": args.group_limit, "epochs": args.epochs}
    start = 0
    if args.load_model:
        checkpoint = torch.load(args.load_model, map_location="cpu", weights_only=False)
        validate_checkpoint_contract(checkpoint["contract"], contract, bool(args.evaluate))
        graph.vgae.load_state_dict(checkpoint["vgae"])
        if not args.evaluate:
            optimizer.load_state_dict(checkpoint["optimizer"])
            start = checkpoint["completed_groups"]
            torch.set_rng_state(checkpoint["torch_rng"])
            random.setstate(checkpoint["python_rng"])
            np.random.set_state(checkpoint["numpy_rng"])
    graph.vgae.train(not bool(args.evaluate))
    if args.group_limit:
        keys = keys[:args.group_limit]
    schedule = []
    rng = random.Random(args.seed)
    for _ in range(1 if args.evaluate else args.epochs):
        epoch_keys = keys.copy()
        if not args.evaluate:
            rng.shuffle(epoch_keys)
        schedule.extend(epoch_keys)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    (args.output.with_suffix(args.output.suffix + ".config.json")).write_text(json.dumps({
        "contract": contract, "evaluate": args.evaluate, "ablate_memory": args.ablate_memory,
        "evaluation_group_ids": keys if args.evaluate else None,
        "llm_concurrency": args.llm_concurrency,
        "edge_threshold": args.edge_threshold if args.evaluate else None,
        "deepseek_thinking_requested": "disabled" if graph.llm_name.lower() == "deepseek-v3.2" else None,
    }, indent=2), encoding="utf-8")
    run_start = perf_counter()
    records = []
    summary_path = args.output.with_suffix(".summary.json")
    with args.output.open("x", encoding="utf-8") as output:
        for position, key in enumerate(schedule[start:], start=start):
            group = groups[key]
            prompts = [session_prompt(group, i) for i in range(len(group["record"]["questions"]))]
            task_roles, task_scores, _ = await selector(prompts, args.agent_dataset)
            selection = [(task_roles[p], task_scores[p]) for p in prompts]
            if any(len(set(roles)) < 2 for roles, _ in selection):
                raise ValueError("Selector returned fewer than two roles; cannot train a communication graph")
            rollouts = []
            # Failures abort before optimizer/checkpoint update; rerun from last completed group.
            with torch.set_grad_enabled(not bool(args.evaluate)):
                for _ in range(1 if args.evaluate else args.graph_samples):
                    rollouts.append(await rollout_group(
                        graph, group, selection, environment, max_steps=args.max_steps,
                        epsilon=args.epsilon, temperature=args.temperature, training=not bool(args.evaluate),
                        ablate_memory=args.ablate_memory, edge_threshold=args.edge_threshold,
                        llm_concurrency=args.llm_concurrency))
                if not args.evaluate:
                    loss, returns, advantages = trajectory_loss(rollouts, args.edge_cost_weight, args.kl_loss_weight)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite group policy loss")
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(graph.vgae.parameters(), 5, error_if_nonfinite=True)
                    optimizer.step()
                else:
                    returns, advantages = [], []
            record = {"group_id": key, "subset": group["subset"], "split": args.evaluate or "train",
                      "position": position, "memory_scope": args.memory_scope,
                      "ablate_memory": args.ablate_memory,
                      "returns": returns, "advantages": advantages,
                      "samples": [r["sessions"] for r in rollouts]}
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            records.append(record)
            summary = summarize(records, perf_counter() - run_start, position + 1 == len(schedule))
            summary["evaluate"] = args.evaluate
            summary["ablate_memory"] = args.ablate_memory
            summary["edge_threshold"] = args.edge_threshold if args.evaluate else None
            summary["scope"] = "This invocation only; resumed runs exclude prior trace files."
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            if not args.evaluate:
                args.save_model.parent.mkdir(parents=True, exist_ok=True)
                temp = args.save_model.with_suffix(".tmp")
                torch.save({"contract": contract, "vgae": graph.vgae.state_dict(),
                            "optimizer": optimizer.state_dict(), "completed_groups": position + 1,
                            "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                            "numpy_rng": np.random.get_state()}, temp)
                temp.replace(args.save_model)
            print(f"{position + 1}/{len(schedule)} {key} rewards={[r['rewards'] for r in rollouts]}")
            if args.evaluate:
                print_evaluation_summary(summary)
    print(f"Metrics summary: {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())
