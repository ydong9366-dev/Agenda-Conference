"""Same-task graph sampling with leave-one-out policy advantages."""

import copy

import numpy as np
import torch
from ExperimentDy.batch_memory import collect_memory_experience, commit_batch_memory_async

from PrePrune.utils.globals import CompletionTokens, Cost, PromptTokens
from PrePrune.utils.topology_trace import extract_executed_edges, log_topology_trace


GRAPH_POLICY_OBJECTIVE = "same_task_graph_policy_loo_v1"


def leave_one_out_advantages(rewards):
    if len(rewards) < 2:
        raise ValueError("Leave-one-out advantages require at least two samples")
    values = torch.as_tensor(rewards).detach()
    return values - (values.sum() - values) / (len(values) - 1)


def graph_policy_loss(log_probs, rewards):
    logs = torch.stack(log_probs)
    advantages = leave_one_out_advantages(rewards).to(logs)
    return -(logs * advantages).mean(), advantages


async def run_graph_policy_batch(
    graph, dataset, selector, records, *, graph_samples, evaluate_answer,
    num_rounds, training_edge_epsilon, sparsity_loss_weight, edge_cost_weight,
    kl_loss_weight, iteration, llm_temperature, domain,
):
    if graph_samples < 2:
        raise ValueError("Graph policy mode requires graph_samples >= 2")
    if num_rounds != 1 or getattr(graph, "optimized_temporal", False):
        raise ValueError("Graph policy mode currently requires one spatial round")

    inputs = [dataset.record_to_input(record) for record in records]
    task2agents, task2scores, _ = await selector([item["task"] for item in inputs], domain)
    losses, kls, sparsities, utilities, rewards, advantages = [], [], [], [], [], []
    processed = invalid = tie_groups = accuracy_contrasts = distinct_total = rollouts = 0
    counters = (Cost.instance(), PromptTokens.instance(), CompletionTokens.instance())
    before_batch = [counter.value for counter in counters]
    memory_experiences = []

    for record, task_input in zip(records, inputs):
        task = task_input["task"]
        agents = list(dict.fromkeys(task2agents.get(task, [])))
        if not agents:
            continue
        missing = set(agents) - {node.role for node in graph.nodes.values()}
        if missing:
            raise ValueError(f"Selected roles missing from graph: {sorted(missing)}")
        expected = dataset.record_to_target_answer(record)
        candidates = []
        # The master graph stays unchanged until all candidates have finished.
        for sample in range(graph_samples if len(agents) > 1 else 1):
            candidate = copy.deepcopy(graph, {id(graph.vgae): graph.vgae})
            before = [counter.value for counter in counters]
            raw, log_prob, edge_weight = await candidate.node_run(
                copy.deepcopy(task_input), agents, num_rounds, threshold=None,
                agent_scores=task2scores.get(task, []),
                sampling_epsilon=training_edge_epsilon, update_memory=False,
                llm_temperature=llm_temperature,
            )
            rollouts += 1
            failed = list(candidate.last_execution_failures)
            answer, correct, is_correct = (
                evaluate_answer(dataset, raw, record, expected)
                if not failed else (None, expected, False)
            )
            edges = extract_executed_edges(candidate, agents)
            density = len(edges) / max(len(agents) * (len(agents) - 1) / 2, 1)
            candidates.append({
                "graph": candidate, "log_prob": log_prob, "edge_weight": edge_weight,
                "edges": edges, "answer": answer, "correct": correct,
                "utility": float(is_correct), "reward": float(is_correct) - edge_cost_weight * density,
                "density": density, "failed": failed,
                "usage": [counter.value - start for counter, start in zip(counters, before)],
            })
            if failed:
                break

        valid = not any(item["failed"] for item in candidates)
        task_advantages = [0.0] * len(candidates)
        distinct = len({
            tuple(sorted((edge["source_role"], edge["target_role"]) for edge in item["edges"]))
            for item in candidates
        })
        if not valid:
            invalid += 1
            print(f"[VGAE GRAPH] Invalid group; no policy or memory update: {task[:60]!r}")
        else:
            processed += 1
            utilities.extend(item["utility"] for item in candidates)
            if len(agents) > 1:
                task_rewards = [item["reward"] for item in candidates]
                policy, task_advantages = graph_policy_loss(
                    [item["log_prob"] for item in candidates], task_rewards,
                )
                task_advantages = task_advantages.detach().cpu().tolist()
                kl = torch.stack([item["graph"].kl_loss for item in candidates]).mean()
                task_sparsities = []
                for item in candidates:
                    sampled_graph = item["graph"]
                    probs = sampled_graph.last_mean_prob_matrix
                    indices = {node_id: i for i, node_id in enumerate(sampled_graph.nodes)}
                    eligible = [
                        probs[indices[source], indices[target]]
                        for (source, target), mask in zip(
                            sampled_graph.potential_spatial_edges, sampled_graph.spatial_masks
                        )
                        if source != target and float(mask) != 0
                        and sampled_graph.nodes[source].role in agents
                        and sampled_graph.nodes[target].role in agents
                    ]
                    task_sparsities.append(torch.stack(eligible).mean() if eligible else probs.sum() * 0)
                sparsity = torch.stack(task_sparsities).mean()
                losses.append(policy + kl_loss_weight * kl + sparsity_loss_weight * sparsity)
                kls.append(kl)
                sparsities.append(sparsity)
                rewards.extend(task_rewards)
                advantages.extend(task_advantages)
                tie_groups += int(max(task_rewards) - min(task_rewards) < 1e-8)
                accuracy_contrasts += int(len({item["utility"] for item in candidates}) > 1)
                distinct_total += distinct

            if graph.memory_scope != "none":
                # Preselect sample zero, never use the answer key to choose memory.
                memory_graph = candidates[0]["graph"]
                memory_experiences.extend(collect_memory_experience(memory_graph, task, agents))

        for sample, (item, advantage) in enumerate(zip(candidates, task_advantages)):
            log_topology_trace(
                phase="train_vgae_graph_policy", domain=domain, task=task,
                selected_agents=agents, agent_scores=task2scores.get(task, []),
                edge_prob_matrix=item["edge_weight"], executed_edges=item["edges"],
                answer=item["answer"], correct_answer=item["correct"],
                is_correct=bool(item["utility"]) if not item["failed"] else None,
                cost_delta=item["usage"][0], prompt_tokens_delta=item["usage"][1],
                completion_tokens_delta=item["usage"][2],
                extra={
                    "iteration": iteration, "sample_index": sample,
                    "graph_samples": graph_samples, "valid_group": valid,
                    "failed_nodes": item["failed"], "distinct_graphs": distinct,
                    "objective": GRAPH_POLICY_OBJECTIVE,
                    "task_reward": item["reward"] if not item["failed"] else None,
                    "advantage": advantage, "edge_density": item["density"],
                    "mean_edge_prob_matrix": item["graph"].last_mean_prob_matrix,
                    "training_edge_epsilon": training_edge_epsilon,
                    "llm_name": graph.llm_name, "llm_temperature": llm_temperature,
                },
            )
        print(f"[VGAE GRAPH] iteration={iteration} samples={len(candidates)} valid={valid} "
              f"distinct={distinct} rewards={[None if item['failed'] else round(item['reward'], 4) for item in candidates]} "
              f"advantages={[round(value, 4) for value in task_advantages]}")

    await commit_batch_memory_async(graph, memory_experiences, llm_temperature)

    def tensor_mean(values):
        return float(torch.stack(values).mean().detach().cpu()) if values else 0.0

    usage = [counter.value - start for counter, start in zip(counters, before_batch)]
    return {
        "loss": torch.stack(losses).mean() if losses else None,
        "avg_kl": tensor_mean(kls), "avg_communication": 0.0,
        "avg_sparsity": tensor_mean(sparsities),
        "accuracy": float(np.mean(utilities)) if utilities else 0.0,
        "avg_advantage": float(np.mean(advantages)) if advantages else 0.0,
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "reward_count": len(rewards), "tasks": len(losses), "processed_tasks": processed,
        "invalid_tasks": invalid, "invalid_ablations": 0,
        "communication_counts": {"positive": 0, "negative": 0, "tie": 0},
        "confirmation_counts": {"positive": 0, "negative": 0, "tie": 0, "conflict": 0, "invalid": 0},
        "cost": usage[0], "prompt_tokens": usage[1], "completion_tokens": usage[2],
        "graph_policy": {
            "rollouts": rollouts, "tie_groups": tie_groups,
            "accuracy_contrast_groups": accuracy_contrasts,
            "mean_distinct_graphs": distinct_total / len(losses) if losses else 0.0,
            "mean_abs_advantage": float(np.mean(np.abs(advantages))) if advantages else 0.0,
        },
    }
