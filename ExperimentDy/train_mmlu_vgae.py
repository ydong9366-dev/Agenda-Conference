"""Train the MMLU VGAE with one optimizer update per training iteration."""

from __future__ import annotations

import argparse
import asyncio
import copy
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from AgentSelection.dataset_config import build_agent_specs
from ExperimentDy.agent_selection_adapter import MMLUAgentSelector
from ExperimentDy.graph_policy_training import GRAPH_POLICY_OBJECTIVE, run_graph_policy_batch
from ExperimentDy.batch_memory import collect_memory_experience, commit_batch_memory_async
from ExperimentDy.online_edge_replay import confirm_intervention, replay_intervention, select_interventions
from PrePrune.graph.vgae_graph import Graph
from PrePrune.llm.model_names import DEFAULT_MODEL_NAME
from PrePrune.utils.const import GDesigner_ROOT
from PrePrune.utils.globals import CompletionTokens, Cost, PromptTokens
from PrePrune.utils.topology_trace import extract_executed_edges, log_topology_trace
from datasets.mmlu_dataset import MMLUDataset
from ExperimentDy.accuracy import Accuracy
from ExperimentDy.topology import get_kwargs

# Register the project agents and prompt set before Graph construction.
import PrePrune.agents.analyze_agent  # noqa: F401,E402
import PrePrune.llm.gpt_chat  # noqa: F401,E402
import PrePrune.prompt.mmlu_prompt_set  # noqa: F401,E402


CHECKPOINT_VERSION = 3


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, value):
        for file in self.files:
            file.write(value)
            file.flush()

    def flush(self):
        for file in self.files:
            file.flush()


def _build_communication_target(
    shape,
    candidates: List[Tuple[float, int, int, str, str]],
    communication_values: Dict[Tuple[str, str], Optional[float]],
    *,
    device,
    dtype,
    blend: float,
):
    target = torch.zeros(shape, dtype=dtype, device=device)
    supervision_mask = torch.zeros_like(target, dtype=torch.bool)
    for _, i, j, source_role, target_role in candidates:
        value = communication_values.get((source_role, target_role))
        if value is None:
            continue
        target[i, j] = (1.0 - blend) * value + blend * 0.5
        supervision_mask[i, j] = True
    return target, supervision_mask


def _communication_label(
    baseline_utility: float,
    ablated_utility: float,
) -> Optional[float]:
    if baseline_utility > ablated_utility:
        return 1.0
    if baseline_utility < ablated_utility:
        return 0.0
    # Equal outcomes do not identify the edge's value. Sparsity has its own loss.
    return None


def _communication_loss(mean_probs, sampled_probs, target, mask):
    if not mask.any():
        return mean_probs.sum() * 0.0
    # Supervise both the executed latent sample and the mean used at evaluation.
    return 0.5 * (
        F.binary_cross_entropy(mean_probs[mask], target[mask])
        + F.binary_cross_entropy(sampled_probs[mask], target[mask])
    )


class _TaskSampler:
    """Iterate through each training record once before reshuffling."""

    def __init__(self, dataset):
        if len(dataset) == 0:
            raise ValueError("The training dataset must not be empty")
        self.dataset = dataset
        self.order = np.random.permutation(len(dataset))
        self.position = 0

    def next_batch(self, batch_size: int):
        if self.position >= len(self.order):
            self.order = np.random.permutation(len(self.dataset))
            self.position = 0

        end = min(self.position + batch_size, len(self.order))
        indices = self.order[self.position:end]
        self.position = end
        return [self.dataset[int(index)] for index in indices]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "dataset_identity": self.dataset_identity(),
            "order": self.order.tolist(),
            "position": self.position,
        }

    def dataset_identity(self):
        identity = getattr(self.dataset, "dataset_identity", None)
        if callable(identity):
            return identity()
        metadata = getattr(self.dataset, "split_metadata", None)
        if metadata is None:
            return None
        return {**metadata, "question_ids": self.dataset._total_df.question_id.tolist()}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if state.get("dataset_identity") != self.dataset_identity():
            raise RuntimeError("Checkpoint training split or question order changed")
        order = np.asarray(state.get("order", []), dtype=int)
        position = int(state.get("position", 0))
        if len(order) != len(self.dataset) or not 0 <= position <= len(order):
            raise RuntimeError("Checkpoint task sampler does not match the dataset")
        self.order = order
        self.position = position


def _checkpoint_schema(graph: Graph) -> Dict[str, Any]:
    schema = {
        "version": CHECKPOINT_VERSION,
        "domain": graph.domain,
        "roles": [node.role for node in graph.nodes.values()],
        "node_feature_dim": graph.node_feature_dim,
        "edge_feature_dim": graph.edge_feature_dim,
        "memory_scope": graph.memory_scope,
        "memory_layout": graph.memory_layout,
    }
    if hasattr(graph, "data_manifest_hash"):
        schema["data_manifest_hash"] = graph.data_manifest_hash
    return schema


def _load_checkpoint(graph: Graph, path: str) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    checkpoint = torch.load(path, map_location="cpu")
    expected_schema = _checkpoint_schema(graph)
    actual_schema = checkpoint.get("schema")
    if actual_schema != expected_schema:
        raise RuntimeError(
            "VGAE checkpoint schema mismatch. "
            f"Expected {expected_schema}, got {actual_schema}. "
            "Use a checkpoint trained with the current feature schema."
        )
    try:
        graph.vgae.load_state_dict(checkpoint["vgae"])
    except RuntimeError as error:
        raise RuntimeError(f"Unable to load VGAE checkpoint {path}: {error}") from error

    memory_state = checkpoint.get("memory_state", {})
    if graph.memory_scope != "none":
        graph.import_memory_state(memory_state)
    print(f"[VGAE] Loaded checkpoint: {path}")
    return checkpoint


def _save_checkpoint(
    graph: Graph,
    optimizer: torch.optim.Optimizer,
    path: Path,
    *,
    iteration: int,
    reward_baseline: float,
    task_sampler: _TaskSampler,
    graph_samples: int = 1,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "vgae": graph.vgae.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration,
            "reward_baseline": reward_baseline,
            "task_sampler": task_sampler.state_dict(),
            "schema": _checkpoint_schema(graph),
            "training_objective": (
                GRAPH_POLICY_OBJECTIVE if graph_samples > 1
                else "policy_plus_confirmed_local_add_remove_v3"
            ),
            "graph_samples": graph_samples,
            "memory_state": (
                graph.export_memory_state() if graph.memory_scope != "none" else {}
            ),
        },
        path,
    )


def _evaluate_dataset_answer(dataset, raw_answer, record, expected_answer):
    """Evaluate ordinary answers or dataset-specific executable answers."""

    evaluator = getattr(dataset, "evaluate_answer", None)
    if evaluator is not None:
        return evaluator(raw_answer, record)

    answer = dataset.postprocess_answer(raw_answer)
    return answer, expected_answer, answer == expected_answer


async def _run_training_batch(
    graph: Graph,
    dataset,
    selector: MMLUAgentSelector,
    records,
    *,
    num_rounds: int,
    density_threshold: float,
    training_edge_epsilon: float,
    ablation_top_k: int,
    communication_loss_weight: float,
    communication_blend: float,
    sparsity_loss_weight: float,
    edge_cost_weight: float,
    ablation_interval: int,
    reward_baseline: float,
    iteration: int,
    llm_temperature: float,
    domain: str = "mmlu",
    kl_loss_weight: float = 2e-5,
):
    if ablation_interval > 0 and ablation_top_k > 0 and (
        num_rounds != 1 or getattr(graph, "optimized_temporal", False)
    ):
        raise ValueError("Local edge interventions require num_rounds=1 and no optimized temporal edges")
    tasks = []
    answers_task: Dict[str, str] = {}
    records_task = {}
    for record in records:
        input_dict = dataset.record_to_input(record)
        task = input_dict["task"]
        tasks.append(task)
        answers_task[task] = dataset.record_to_target_answer(record)
        records_task[task] = record

    task2agents, task2scores, _ = await selector(tasks, domain)
    task_losses = []
    kl_losses = []
    communication_losses = []
    sparsity_losses = []
    utilities = []
    rewards = []
    advantages = []
    invalid_tasks = 0
    invalid_ablations = 0
    communication_counts = {"positive": 0, "negative": 0, "tie": 0}
    confirmation_counts = {"positive": 0, "negative": 0, "tie": 0, "conflict": 0, "invalid": 0}
    cost_total = 0.0
    prompt_tokens_total = 0.0
    completion_tokens_total = 0.0
    memory_experiences = []

    for task in tasks:
        agents = task2agents.get(task, [])
        if not agents:
            print(f"[VGAE] Skipping task without selected agents: {task[:50]!r}")
            continue

        task_graph = copy.deepcopy(graph)
        task_graph.vgae = graph.vgae
        input_dict = dataset.str_task_to_input(task)
        correct_answer = answers_task[task]

        cost_before = Cost.instance().value
        prompt_before = PromptTokens.instance().value
        completion_before = CompletionTokens.instance().value

        baseline_graph = copy.deepcopy(task_graph)
        baseline_graph.vgae = graph.vgae
        raw_answer, log_prob, edge_weight = await baseline_graph.node_run(
            input_dict,
            agents,
            num_rounds,
            # Explore during training; the density threshold is used at eval.
            threshold=None,
            agent_scores=task2scores.get(task, []),
            sampling_epsilon=training_edge_epsilon,
            update_memory=False,
            llm_temperature=llm_temperature,
        )

        if baseline_graph.last_execution_failures:
            invalid_tasks += 1
            cost_total += Cost.instance().value - cost_before
            prompt_tokens_total += PromptTokens.instance().value - prompt_before
            completion_tokens_total += CompletionTokens.instance().value - completion_before
            print(f"[VGAE] Skipping invalid task: failed nodes={baseline_graph.last_execution_failures}")
            continue

        memory_experiences.extend(collect_memory_experience(baseline_graph, task, agents))

        answer, correct_answer, is_correct = _evaluate_dataset_answer(
            dataset, raw_answer, records_task[task], correct_answer
        )
        accuracy = Accuracy()
        accuracy.update(answer, correct_answer)
        utility = 1.0 if is_correct else 0.0
        utilities.append(utility)

        baseline_mean_prob_matrix = baseline_graph.last_mean_prob_matrix
        baseline_sampled_prob_matrix = baseline_graph.last_prob_matrix
        baseline_executed_edges = extract_executed_edges(baseline_graph, agents)
        baseline_edge_roles = [
            [edge["source_role"], edge["target_role"]]
            for edge in baseline_executed_edges
        ]
        executed_role_pairs = {
            (edge["source_role"], edge["target_role"])
            for edge in baseline_executed_edges
        }
        selected_roles = list(agents)
        max_dag_edges = max(len(selected_roles) * (len(selected_roles) - 1) / 2, 1)
        edge_density = len(baseline_executed_edges) / max_dag_edges
        task_reward = utility - edge_cost_weight * edge_density
        advantage = task_reward - reward_baseline
        if len(selected_roles) > 1:
            rewards.append(task_reward)
            advantages.append(advantage)
        ablation_enabled = (
            ablation_interval > 0 and iteration % ablation_interval == 0
        )
        role_to_index = {node.role: index for index, node in enumerate(baseline_graph.nodes.values())}
        active_indices = [role_to_index[role] for role in selected_roles]
        allowed_edges = {
            (baseline_graph.nodes[source].role, baseline_graph.nodes[target].role)
            for (source, target), mask in zip(
                baseline_graph.potential_spatial_edges, baseline_graph.spatial_masks
            ) if float(mask) != 0
        }
        candidate_edges = select_interventions(
            baseline_mean_prob_matrix[active_indices][:, active_indices].detach().cpu().tolist(),
            selected_roles, baseline_edge_roles, allowed_edges,
            ablation_top_k if ablation_enabled else 0,
        )

        communication_values: Dict[Tuple[str, str], Optional[float]] = {}
        ablation_records = []
        for trace_score, _, _, source_role, target_role in candidate_edges:
            replay = await replay_intervention(
                task_graph, baseline_graph, input_dict, selected_roles,
                (source_role, target_role), llm_temperature,
            )
            print(f"[VGAE INTERVENTION] operation={replay['operation']} "
                  f"edge={source_role}->{target_role} affected={replay['affected_roles']} "
                  f"reused={replay['reused_roles']}")
            if replay["failed_nodes"]:
                invalid_ablations += 1
                ablation_records.append({
                    "source_role": source_role,
                    "target_role": target_role,
                    "communication_value": None,
                    "invalid_execution": True,
                    "replay": replay,
                })
                print(f"[VGAE] Skipping invalid ablation: {source_role}->{target_role}")
                continue
            intervention_answer, _, intervention_is_correct = (
                _evaluate_dataset_answer(
                    dataset,
                    replay["answer"],
                    records_task[task],
                    correct_answer,
                )
            )
            intervention_utility = 1.0 if intervention_is_correct else 0.0
            with_edge, without_edge = (
                (utility, intervention_utility) if (source_role, target_role) in executed_role_pairs
                else (intervention_utility, utility)
            )
            delta = with_edge - without_edge
            communication_value = _communication_label(with_edge, without_edge)
            communication_counts[
                "tie" if communication_value is None else
                ("positive" if communication_value == 1.0 else "negative")
            ] += 1
            confirmation = None
            if communication_value is not None:
                confirmation = await confirm_intervention(
                    task_graph, baseline_graph, input_dict, selected_roles,
                    (source_role, target_role), llm_temperature, delta,
                    lambda raw: float(_evaluate_dataset_answer(
                        dataset, raw, records_task[task], correct_answer
                    )[2]),
                )
                communication_value = confirmation["label"]
                category = confirmation["status"]
                if category == "confirmed":
                    category = "positive" if communication_value == 1 else "negative"
                confirmation_counts[category] += 1
                print(f"[VGAE CONFIRM] edge={source_role}->{target_role} initial_delta={delta} "
                      f"repeat_delta={confirmation['delta']} status={confirmation['status']}")
            communication_values[(source_role, target_role)] = communication_value
            ablation_records.append(
                {
                    "source_role": source_role,
                    "target_role": target_role,
                    "trace_score": float(trace_score),
                    "operation": replay["operation"],
                    "baseline_utility": utility,
                    "intervention_answer": intervention_answer,
                    "intervention_utility": intervention_utility,
                    "with_edge_utility": with_edge,
                    "without_edge_utility": without_edge,
                    "delta": delta,
                    "communication_value": communication_value,
                    "confirmation": confirmation,
                    "replay": replay,
                }
            )

        communication_loss = torch.tensor(0.0, dtype=torch.float32)
        sparsity_loss = torch.tensor(0.0, dtype=torch.float32)
        informative_communication_edges = 0
        if baseline_mean_prob_matrix is not None and len(selected_roles) > 1:
            if len(active_indices) == len(selected_roles):
                pred_active = baseline_mean_prob_matrix[active_indices][
                    :, active_indices
                ]
                off_diagonal_mask = ~torch.eye(
                    len(selected_roles),
                    dtype=torch.bool,
                    device=pred_active.device,
                )
                sparsity_loss = pred_active[off_diagonal_mask].mean()
                target_active, supervision_mask = _build_communication_target(
                    pred_active.shape,
                    candidate_edges,
                    communication_values,
                    device=pred_active.device,
                    dtype=pred_active.dtype,
                    blend=communication_blend,
                )
                informative_communication_edges = int(
                    supervision_mask.sum().detach().cpu().item()
                )
                if informative_communication_edges > 0:
                    sampled_active = baseline_sampled_prob_matrix[active_indices][
                        :, active_indices
                    ]
                    communication_loss = _communication_loss(
                        pred_active, sampled_active, target_active, supervision_mask,
                    )

        log_topology_trace(
            phase="train_vgae_iterative",
            domain=domain,
            task=task,
            selected_agents=agents,
            agent_scores=task2scores.get(task, []),
            edge_prob_matrix=edge_weight,
            executed_edges=baseline_executed_edges,
            answer=answer,
            correct_answer=correct_answer,
            is_correct=answer == correct_answer,
            cost_delta=Cost.instance().value - cost_before,
            prompt_tokens_delta=PromptTokens.instance().value - prompt_before,
            completion_tokens_delta=(
                CompletionTokens.instance().value - completion_before
            ),
            extra={
                "iteration": iteration,
                "num_rounds": num_rounds,
                "density_threshold": density_threshold,
                "training_edge_epsilon": training_edge_epsilon,
                "ablation_top_k": ablation_top_k,
                "ablation_interval": ablation_interval,
                "ablation_performed": ablation_enabled,
                "communication_blend": communication_blend,
                "communication_loss_weight": communication_loss_weight,
                "intervention_protocol": "local_add_remove_v1",
                "confirmation_protocol": "single_paired_local_confirmation_v1",
                "llm_name": graph.llm_name,
                "llm_temperature": llm_temperature,
                "communication_loss": float(communication_loss.detach().cpu().item()),
                "informative_communication_edges": informative_communication_edges,
                "mean_edge_prob_matrix": baseline_mean_prob_matrix,
                "reward_baseline": reward_baseline,
                "task_reward": task_reward,
                "advantage": advantage,
                "edge_density": edge_density,
                "sparsity_loss": float(sparsity_loss.detach().cpu().item()),
                "communication_values": ablation_records,
            },
        )

        kl_loss = baseline_graph.kl_loss
        if len(selected_roles) > 1:
            policy_loss = -log_prob * advantage
            task_loss = (
                policy_loss
                + kl_loss_weight * kl_loss
                + communication_loss_weight * communication_loss
                + sparsity_loss_weight * sparsity_loss
            )
            task_losses.append(task_loss)
            kl_losses.append(kl_loss)
            communication_losses.append(communication_loss)
            sparsity_losses.append(sparsity_loss)

        cost_total += Cost.instance().value - cost_before
        prompt_tokens_total += PromptTokens.instance().value - prompt_before
        completion_tokens_total += (
            CompletionTokens.instance().value - completion_before
        )

        print(f"[VGAE] Iteration {iteration} answer: {answer!r}")
        print(f"[VGAE] Iteration {iteration} correct: {correct_answer!r}")

    memory_cost_before = Cost.instance().value
    memory_prompt_before = PromptTokens.instance().value
    memory_completion_before = CompletionTokens.instance().value
    await commit_batch_memory_async(graph, memory_experiences, llm_temperature)
    cost_total += Cost.instance().value - memory_cost_before
    prompt_tokens_total += PromptTokens.instance().value - memory_prompt_before
    completion_tokens_total += CompletionTokens.instance().value - memory_completion_before
    return {
        "loss": torch.mean(torch.stack(task_losses)) if task_losses else None,
        "avg_kl": (
            float(torch.mean(torch.stack(kl_losses)).detach().cpu().item())
            if kl_losses else 0.0
        ),
        "avg_communication": float(
            torch.mean(torch.stack(communication_losses)).detach().cpu().item()
        ) if communication_losses else 0.0,
        "avg_sparsity": float(
            torch.mean(torch.stack(sparsity_losses)).detach().cpu().item()
        ) if sparsity_losses else 0.0,
        "accuracy": float(np.mean(utilities)) if utilities else 0.0,
        "avg_advantage": float(np.mean(advantages)) if advantages else 0.0,
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "reward_count": len(rewards),
        "tasks": len(task_losses),
        "processed_tasks": len(utilities),
        "invalid_tasks": invalid_tasks,
        "invalid_ablations": invalid_ablations,
        "communication_counts": communication_counts,
        "confirmation_counts": confirmation_counts,
        "cost": cost_total,
        "prompt_tokens": prompt_tokens_total,
        "completion_tokens": completion_tokens_total,
    }


async def train_vgae(
    graph: Graph,
    dataset,
    selector: MMLUAgentSelector,
    *,
    iterations: int,
    batch_size: int,
    num_rounds: int,
    lr: float,
    save_path: Path,
    density_threshold: float,
    ablation_top_k: int,
    communication_loss_weight: float,
    communication_blend: float,
    ablation_interval: int,
    reward_baseline_decay: float = 0.9,
    domain: str = "mmlu",
    training_edge_epsilon: float = 0.10,
    training_edge_epsilon_final: float = 0.01,
    sparsity_loss_weight: float = 0.01,
    edge_cost_weight: float = 0.05,
    kl_loss_weight: float = 2e-5,
    llm_temperature: float = 0.0,
    resume_state: Optional[Dict[str, Any]] = None,
    graph_samples: int = 1,
) -> None:
    if graph_samples < 1:
        raise ValueError("graph-samples must be positive")
    if graph_samples > 1 and (
        num_rounds != 1 or getattr(graph, "optimized_temporal", False)
    ):
        raise ValueError("Graph policy mode currently requires one spatial round")
    if resume_state is not None:
        previous_graph_mode = resume_state.get("training_objective") == GRAPH_POLICY_OBJECTIVE
        if previous_graph_mode != (graph_samples > 1) or (
            previous_graph_mode and resume_state.get("graph_samples") != graph_samples
        ):
            raise ValueError("Checkpoint training objective or graph-samples changed; start with --load-model=")
    if not 0.0 <= training_edge_epsilon < 1.0:
        raise ValueError("training_edge_epsilon must be in [0, 1)")
    if not 0.0 <= training_edge_epsilon_final < 1.0:
        raise ValueError("training_edge_epsilon_final must be in [0, 1)")
    if training_edge_epsilon_final > training_edge_epsilon:
        raise ValueError(
            "training_edge_epsilon_final must not exceed training_edge_epsilon"
        )
    if not 0.0 <= communication_blend < 1.0:
        raise ValueError("communication_blend must be in [0, 1)")
    if sparsity_loss_weight < 0.0 or edge_cost_weight < 0.0:
        raise ValueError("sparsity and edge cost weights must be non-negative")
    if kl_loss_weight < 0.0 or communication_loss_weight < 0.0:
        raise ValueError("KL and communication weights must be non-negative")
    if not 0.0 <= llm_temperature <= 2.0:
        raise ValueError("llm_temperature must be between 0 and 2")
    if graph_samples == 1 and ablation_interval > 0 and ablation_top_k > 0 and (
        num_rounds != 1 or getattr(graph, "optimized_temporal", False)
    ):
        raise ValueError("Local edge interventions require num_rounds=1 and no optimized temporal edges")

    optimizer = torch.optim.Adam(
        graph.vgae.parameters(),
        lr=lr,
        weight_decay=1e-5,
    )
    graph.vgae.train()
    task_sampler = _TaskSampler(dataset)
    reward_baseline = 0.5
    start_iteration = 0
    if resume_state is not None:
        if "optimizer" in resume_state:
            optimizer.load_state_dict(resume_state["optimizer"])
        if "task_sampler" in resume_state:
            task_sampler.load_state_dict(resume_state["task_sampler"])
        reward_baseline = float(resume_state.get("reward_baseline", reward_baseline))
        start_iteration = int(resume_state.get("iteration", 0))

    for iteration in range(start_iteration + 1, iterations + 1):
        progress = (iteration - 1) / max(iterations - 1, 1)
        current_edge_epsilon = (
            training_edge_epsilon
            + progress * (training_edge_epsilon_final - training_edge_epsilon)
        )
        records = task_sampler.next_batch(batch_size)
        common = dict(
            num_rounds=num_rounds, training_edge_epsilon=current_edge_epsilon,
            sparsity_loss_weight=sparsity_loss_weight, edge_cost_weight=edge_cost_weight,
            kl_loss_weight=kl_loss_weight, iteration=iteration,
            llm_temperature=llm_temperature, domain=domain,
        )
        if graph_samples > 1:
            summary = await run_graph_policy_batch(
                graph, dataset, selector, records, graph_samples=graph_samples,
                evaluate_answer=_evaluate_dataset_answer, **common,
            )
        else:
            summary = await _run_training_batch(
                graph, dataset, selector, records, density_threshold=density_threshold,
                ablation_top_k=ablation_top_k, communication_loss_weight=communication_loss_weight,
                communication_blend=communication_blend, ablation_interval=ablation_interval,
                reward_baseline=reward_baseline, **common,
            )
        if summary["loss"] is not None:
            if not torch.isfinite(summary["loss"]):
                raise RuntimeError("Nonfinite VGAE loss; checkpoint not updated")
            optimizer.zero_grad()
            summary["loss"].backward()
            torch.nn.utils.clip_grad_norm_(
                graph.vgae.parameters(), max_norm=5.0, error_if_nonfinite=True
            )
            optimizer.step()
        else:
            print(
                f"[VGAE] Iteration {iteration}: no multi-agent topology to optimize"
            )
        if graph_samples == 1 and summary["reward_count"] > 0:
            reward_baseline = (
                reward_baseline_decay * reward_baseline
                + (1.0 - reward_baseline_decay) * summary["avg_reward"]
            )

        _save_checkpoint(
            graph,
            optimizer,
            save_path,
            iteration=iteration,
            reward_baseline=reward_baseline,
            task_sampler=task_sampler,
            graph_samples=graph_samples,
        )
        loss_value = (
            f"{summary['loss'].item():.6f}"
            if summary["loss"] is not None
            else "n/a"
        )
        print(
            f"[VGAE] iteration={iteration}/{iterations} "
            f"tasks={summary['tasks']} "
            f"invalid_tasks={summary['invalid_tasks']} "
            f"invalid_ablations={summary['invalid_ablations']} "
            f"loss={loss_value} "
            f"kl={summary['avg_kl']:.6f} "
            f"communication={summary['avg_communication']:.6f} "
            f"observed_communication_labels={summary['communication_counts']} "
            f"confirmation_labels={summary['confirmation_counts']} "
            f"sparsity={summary['avg_sparsity']:.6f} "
            f"edge_epsilon={current_edge_epsilon:.4f} "
            f"accuracy={summary['accuracy']:.4f} "
            f"advantage={summary['avg_advantage']:.4f} "
            f"reward_baseline={reward_baseline:.4f} "
            f"cost={summary['cost']:.6f} "
            f"prompt_tokens={summary['prompt_tokens']:.0f} "
            f"completion_tokens={summary['completion_tokens']:.0f}"
        )
        print(f"[VGAE] checkpoint saved: {save_path}")
        if graph_samples > 1:
            print(f"[VGAE GRAPH SUMMARY] {summary['graph_policy']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Iterative MMLU VGAE training with AgentSelection."
    )
    parser.add_argument("--selection-model-dir", required=True)
    parser.add_argument("--capability-model", default=None)
    parser.add_argument("--max-agents", type=int, default=6)
    parser.add_argument("--f2-weight", type=float, default=0.5)
    parser.add_argument("--selection-budget", type=float, default=None)
    parser.add_argument("--selection-min-gain", type=float, default=0.03)
    parser.add_argument("--selection-target-utility", type=float, default=None)
    parser.add_argument(
        "--selection-device", default="auto", choices=["auto", "cpu", "cuda"]
    )
    parser.add_argument("--selection-concurrency", type=int, default=4)

    parser.add_argument("--mode", default="FullConnected")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--graph-samples", type=int, default=1,
                        help="1: legacy edge supervision; >=2: same-task graph policy with a leave-one-out baseline.")
    parser.add_argument("--num-iterations", type=int, default=10)
    parser.add_argument("--num-rounds", type=int, default=1)
    parser.add_argument("--llm-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--decision-method", default="FinalRefer")
    parser.add_argument("--optimized-temporal", action="store_true")
    parser.add_argument("--load-model", default="")
    parser.add_argument("--save-model", default="models/vgae/mmlu/model.pth")
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--density-threshold", type=float, default=0.5)
    parser.add_argument(
        "--training-edge-epsilon",
        type=float,
        default=0.10,
        help="Exploration probability mixed into edge sampling during training.",
    )
    parser.add_argument(
        "--training-edge-epsilon-final",
        type=float,
        default=0.01,
        help="Final exploration probability reached at the last training iteration.",
    )
    parser.add_argument("--ablation-top-k", type=int, default=1,
                        help="Maximum local add/remove edge experiments per task.")
    parser.add_argument(
        "--ablation-interval",
        type=int,
        default=1,
        help="Run local add/remove edge experiments every N iterations; 0 disables them.",
    )
    parser.add_argument("--communication-loss-weight", type=float, default=0.25)
    parser.add_argument("--communication-blend", type=float, default=0.1)
    parser.add_argument("--kl-loss-weight", type=float, default=2e-5)
    parser.add_argument("--sparsity-loss-weight", type=float, default=0.0)
    parser.add_argument("--edge-cost-weight", type=float, default=0.01)
    parser.add_argument("--llm-temperature", type=float, default=0.0)
    parser.add_argument(
        "--reward-baseline-decay",
        type=float,
        default=0.9,
        help="EMA decay for the utility baseline used by the policy loss.",
    )
    parser.add_argument(
        "--memory-scope",
        default="session",
        choices=["none", "session", "persistent"],
    )
    parser.add_argument(
        "--memory-layout", default="global", choices=["global", "role_files"]
    )
    parser.add_argument("--memory-race-probe", action="store_true")
    parser.add_argument("--detect-state-race", action="store_true")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    if args.num_iterations < 1 or args.batch_size < 1:
        raise ValueError("num-iterations and batch-size must be positive")
    if args.graph_samples < 1:
        raise ValueError("graph-samples must be positive")
    if args.graph_samples > 1 and (args.num_rounds != 1 or args.optimized_temporal):
        raise ValueError("Graph policy mode currently requires one spatial round")
    if args.train_limit is not None and args.train_limit < 1:
        raise ValueError("train-limit must be positive")
    if args.ablation_interval < 0:
        raise ValueError("ablation-interval must be non-negative")
    if not 0.0 <= args.reward_baseline_decay < 1.0:
        raise ValueError("reward-baseline-decay must be in [0, 1)")
    if not 0.0 <= args.training_edge_epsilon < 1.0:
        raise ValueError("training-edge-epsilon must be in [0, 1)")
    if not 0.0 <= args.training_edge_epsilon_final < 1.0:
        raise ValueError("training-edge-epsilon-final must be in [0, 1)")
    if not 0.0 <= args.communication_blend < 1.0:
        raise ValueError("communication-blend must be in [0, 1)")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / datetime.now().strftime(
        f"{args.llm_name}_vgae_training_%Y-%m-%d_%H-%M-%S.txt"
    )
    log_file = log_path.open("w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = sys.stdout

    _, agent_specs = build_agent_specs("mmlu")
    selector = MMLUAgentSelector(
        model_dir=args.selection_model_dir,
        max_agents=args.max_agents,
        device=args.selection_device,
        capability_model=args.capability_model,
        f2_weight=args.f2_weight,
        budget=args.selection_budget,
        min_gain=args.selection_min_gain,
        target_utility=args.selection_target_utility,
        max_concurrency=args.selection_concurrency,
    )

    agent_names = ["AnalyzeAgent"] * len(agent_specs)
    kwargs = get_kwargs(args.mode, len(agent_names))
    kwargs["node_kwargs"] = [{"role": agent.name} for agent in agent_specs]
    graph = Graph(
        domain="mmlu",
        llm_name=args.llm_name,
        agent_names=agent_names,
        decision_method=args.decision_method,
        optimized_spatial=True,
        optimized_temporal=args.optimized_temporal,
        memory_scope=args.memory_scope,
        memory_layout=args.memory_layout,
        memory_race_probe=args.memory_race_probe,
        detect_state_race=args.detect_state_race,
        **kwargs,
    )

    dataset_train = MMLUDataset("dev")
    if len(dataset_train) == 0:
        raise ValueError("No MMLU training questions found in datasets/MMLU/data/dev")
    if args.train_limit is not None:
        dataset_train._total_df = (
            dataset_train._total_df
            .iloc[: args.train_limit]
            .reset_index(drop=True)
        )

    resume_state = _load_checkpoint(graph, args.load_model)
    save_path = Path(args.save_model)
    if not save_path.is_absolute():
        save_path = Path(GDesigner_ROOT) / save_path

    print("[ExperimentDy] Iterative AgentSelection -> VGAE training")
    print(f"[ExperimentDy] selection model: {args.selection_model_dir}")
    print(f"[ExperimentDy] llm model: {args.llm_name}")
    print(f"[ExperimentDy] batch size: {args.batch_size}")
    print(f"[ExperimentDy] training questions: {len(dataset_train)}")
    print(f"[ExperimentDy] optimizer steps: {args.num_iterations}")
    print(f"[ExperimentDy] training edge epsilon: {args.training_edge_epsilon}")
    print(
        f"[ExperimentDy] final training edge epsilon: "
        f"{args.training_edge_epsilon_final}"
    )
    print("[ExperimentDy] sampling: shuffled without replacement per epoch")
    print(f"[ExperimentDy] memory scope: {args.memory_scope}")
    if args.graph_samples > 1:
        print(f"[ExperimentDy] graph policy: {args.graph_samples} independent samples per multi-agent task")
        print("[ExperimentDy] same-task leave-one-out baseline; edge replay, communication BCE and EMA disabled")
        print("[ExperimentDy] reward = correctness - edge_cost_weight * DAG density")
        print("[ExperimentDy] accuracy reports all valid rollouts, not best-of-M or validation accuracy")
    print(f"[ExperimentDy] checkpoint: {save_path}")
    print(f"[ExperimentDy] log: {log_path}")

    await train_vgae(
        graph,
        dataset_train,
        selector,
        iterations=args.num_iterations,
        batch_size=args.batch_size,
        num_rounds=args.num_rounds,
        lr=args.lr,
        save_path=save_path,
        density_threshold=args.density_threshold,
        training_edge_epsilon=args.training_edge_epsilon,
        ablation_top_k=args.ablation_top_k,
        communication_loss_weight=args.communication_loss_weight,
        communication_blend=args.communication_blend,
        kl_loss_weight=args.kl_loss_weight,
        sparsity_loss_weight=args.sparsity_loss_weight,
        edge_cost_weight=args.edge_cost_weight,
        ablation_interval=args.ablation_interval,
        reward_baseline_decay=args.reward_baseline_decay,
        training_edge_epsilon_final=args.training_edge_epsilon_final,
        llm_temperature=args.llm_temperature,
        resume_state=resume_state,
        graph_samples=args.graph_samples,
    )


if __name__ == "__main__":
    asyncio.run(main())
