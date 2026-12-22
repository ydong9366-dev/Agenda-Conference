"""Evaluate the VGAE graph after AgentSelection chooses the active roles."""

from __future__ import annotations

import asyncio
import copy
import time
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import torch

from PrePrune.graph.vgae_graph import Graph
from PrePrune.utils.globals import CompletionTokens, Cost, PromptTokens
from PrePrune.utils.topology_trace import extract_executed_edges, log_topology_trace
from ExperimentDy.accuracy import Accuracy
from ExperimentDy.train_mmlu_vgae import _evaluate_dataset_answer
from ExperimentDy.batch_memory import collect_memory_experience, commit_batch_memory_async


def _resolve_edge_threshold(threshold, score_range=None):
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("density-threshold must be between 0 and 1")
    if score_range is None:
        return threshold
    if len(score_range) != 2 or not 0.0 <= score_range[0] < score_range[1] <= 1.0:
        raise ValueError("edge-score-range requires 0 <= LOW < HIGH <= 1")
    # Comparing clipped scores is equivalent to this raw-probability cutoff.
    # At score threshold zero, every eligible edge passes, including p < LOW.
    if threshold == 0.0:
        return 0.0
    low, high = score_range
    return low + threshold * (high - low)


def _remap_edge_scores(edge_weight, score_range):
    low, high = score_range
    raw = np.asarray(edge_weight, dtype=float)
    # Keep zero placeholders for masked, diagonal and cycle-blocked entries.
    return np.where(raw > 0, np.clip((raw - low) / (high - low), 0, 1), 0)


async def evaluate(
    graph: Graph,
    dataset,
    agent_selector,
    num_rounds: int = 1,
    limit_questions: Optional[int] = None,
    eval_batch_size: int = 1,
    domain: str = "mmlu",
    density_threshold: float = 0.5,
    llm_temperature: float = 0.0,
    edge_score_range: Optional[tuple[float, float]] = None,
    llm_concurrency: int = 4,
) -> float:
    """Run MMLU evaluation with AgentSelection and state-isolated execution."""

    if eval_batch_size < 1 or llm_concurrency < 1:
        raise ValueError("eval_batch_size and llm_concurrency must be positive")

    effective_threshold = _resolve_edge_threshold(density_threshold, edge_score_range)
    if edge_score_range is not None:
        if not getattr(graph, "optimized_spatial", False):
            raise ValueError("edge-score-range requires optimized spatial evaluation")
        print(
            f"[EDGE SCORE REMAP] range={tuple(edge_score_range)} "
            f"score_threshold={density_threshold} raw_threshold={effective_threshold:.6f}; "
            "postprocessing only, not calibrated probabilities"
        )

    # Evaluation must use the posterior mean and disable GAT dropout. Training
    # explicitly switches the shared VGAE back to train mode.
    graph.vgae.eval()

    tasks: List[str] = []
    answers_task: Dict[str, str] = {}
    records_task = {}

    def eval_loader(batch_size: int) -> Iterator[List[Any]]:
        records = []
        for index, record in enumerate(dataset):
            if limit_questions is not None and index >= limit_questions:
                break
            records.append(record)
            if len(records) >= batch_size:
                yield records
                records = []
        if records:
            yield records

    for batch in eval_loader(eval_batch_size):
        for record in batch:
            input_dict = dataset.record_to_input(record)
            task = input_dict["task"]
            tasks.append(task)
            answers_task[task] = dataset.record_to_target_answer(record)
            records_task[task] = record

    task2agents, task2scores, _ = await agent_selector(tasks, domain)
    accuracy = Accuracy()
    failed_tasks = 0
    eval_semaphore = asyncio.Semaphore(max(1, eval_batch_size))
    llm_semaphore = asyncio.Semaphore(llm_concurrency)
    print(
        f"[EVALUATION CONCURRENCY] tasks={eval_batch_size} "
        f"llm_calls={llm_concurrency}"
    )
    if getattr(graph, "memory_scope", "none") != "none":
        print(f"[BATCH MEMORY] policy=batch_end batch_size={eval_batch_size}")

    async def run_one_task(task: str, agents: List[str]):
        nonlocal failed_tasks
        async with eval_semaphore:
            answer_counted = False
            try:
                realized_graph = copy.deepcopy(graph)
                input_dict = dataset.str_task_to_input(task)
                correct_answer = answers_task[task]
                cost_before = Cost.instance().value
                prompt_before = PromptTokens.instance().value
                completion_before = CompletionTokens.instance().value

                raw_answer, _, edge_weight = await realized_graph.node_run(
                    input_dict,
                    agents,
                    num_rounds,
                    threshold=effective_threshold,
                    agent_scores=task2scores.get(task, []),
                    update_memory=False,
                    llm_temperature=llm_temperature,
                    llm_semaphore=llm_semaphore,
                )
                evaluation_details = {}
                if domain == "humaneval":
                    result, evaluation_details = dataset.evaluate_answer_with_details(
                        raw_answer, records_task[task]
                    )
                    answer, expected_answer, is_correct = result
                else:
                    answer, expected_answer, is_correct = _evaluate_dataset_answer(
                        dataset, raw_answer, records_task[task], correct_answer
                    )
                accuracy.update(answer, expected_answer)
                answer_counted = True

                score_trace = {}
                if edge_score_range is not None:
                    scores = _remap_edge_scores(edge_weight, edge_score_range)
                    score_trace = {
                        "edge_score_mapping": "fixed_linear_clip",
                        "edge_score_range": list(edge_score_range),
                        "edge_score_threshold": density_threshold,
                        "effective_raw_threshold": effective_threshold,
                        "edge_score_matrix": scores,
                        "edge_score_note": "Normalized scores, not probabilities; zero also marks unrecorded entries.",
                    }

                log_topology_trace(
                    phase="eval_agent_selection",
                    domain=domain,
                    task=task,
                    selected_agents=agents,
                    agent_scores=task2scores.get(task, []),
                    edge_prob_matrix=edge_weight,
                    executed_edges=extract_executed_edges(realized_graph, agents),
                    answer=answer,
                    correct_answer=expected_answer,
                    is_correct=is_correct,
                    cost_delta=Cost.instance().value - cost_before,
                    prompt_tokens_delta=PromptTokens.instance().value - prompt_before,
                    completion_tokens_delta=(
                        CompletionTokens.instance().value - completion_before
                    ),
                    extra={
                        **getattr(realized_graph, "ablation_trace", {}),
                        **score_trace,
                        **evaluation_details,
                        "num_rounds": num_rounds,
                        "density_threshold": density_threshold,
                        "selection": "AgentSelection.selector",
                        "memory_scope": getattr(realized_graph, "memory_scope", "none"),
                        "memory_update_policy": (
                            "batch_end" if getattr(graph, "memory_scope", "none") != "none"
                            else "disabled"
                        ),
                        "memory_batch_size": eval_batch_size,
                        "executed_edge_count": len(
                            extract_executed_edges(realized_graph, agents)
                        ),
                    },
                )
                return collect_memory_experience(realized_graph, task, agents)
            except Exception as error:
                if not answer_counted:
                    accuracy.update("", answers_task[task])
                failed_tasks += 1
                print(f"[AgentSelection Evaluation Error] {error}")
            finally:
                print(
                    f"[Evaluation Progress] {accuracy._num_total}/{len(tasks)} "
                    f"Accuracy: {accuracy.get():.2%} "
                    f"({accuracy._num_correct}/{accuracy._num_total}) "
                    f"FailedTasks: {failed_tasks}",
                    flush=True,
                )

    start = time.time()
    # Grad mode is thread-local, not coroutine-local: use one context for all tasks.
    with torch.no_grad():
        if getattr(graph, "memory_scope", "none") == "none":
            await asyncio.gather(*(run_one_task(task, task2agents[task]) for task in tasks))
        else:
            for start_index in range(0, len(tasks), eval_batch_size):
                batch = tasks[start_index:start_index + eval_batch_size]
                results = await asyncio.gather(
                    *(run_one_task(task, task2agents[task]) for task in batch)
                )
                experiences = [item for result in results if result for item in result]
                await commit_batch_memory_async(
                    graph, experiences, llm_temperature, max_concurrency=llm_concurrency
                )
    print(
        f"[AgentSelection Evaluation] time={time.time() - start:.3f}s "
        f"questions={len(tasks)}"
    )
    print(f"Cost: {Cost.instance().value}")
    print(f"PromptTokens: {PromptTokens.instance().value}")
    print(f"CompletionTokens: {CompletionTokens.instance().value}")
    print(f"FailedTasks: {failed_tasks}")
    accuracy.print()
    return accuracy.get()
