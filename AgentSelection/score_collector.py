"""Collect task-agent compatibility scores without generating task answers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from AgentSelection.agent_runner import AgentSpec
from AgentSelection.data_loader import TaskRecord
from AgentSelection.task_agent_scorer import TaskAgentScorer


def collect_score_data(
    tasks: Iterable[TaskRecord],
    agents: Iterable[AgentSpec],
    scorer: TaskAgentScorer,
    output_path: str | Path,
    resume: bool = True,
) -> int:
    """Write one task-agent compatibility row for every requested pair."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = _read_completed_keys(output) if resume else set()
    agent_list = list(agents)
    written = 0

    with output.open("a", encoding="utf-8") as file:
        for task in tasks:
            task_key = (task.dataset, task.split, task.task_id)
            if all((*task_key, agent.agent_id) in completed for agent in agent_list):
                continue

            # 每个任务只调用一次批量评分接口，再为每个智能体写一行记录。
            score_details = scorer.score_details(task, agent_list)
            for agent in agent_list:
                key = (*task_key, agent.agent_id)
                if key in completed:
                    continue
                scores = score_details[agent.agent_id]
                row = {
                    "task_id": task.task_id,
                    "dataset": task.dataset,
                    "split": task.split,
                    "task_text": task.prompt,
                    "reference_answer": task.reference_answer,
                    "task_category": (
                        task.metadata.get("category")
                        or task.metadata.get("subject")
                        or task.metadata.get("domain")
                    ),
                    "agent_id": agent.agent_id,
                    "agent_name": agent.name,
                    "agent_description": agent.description,
                    **scores,
                    # 保留旧字段名，便于后续特征处理代码直接读取混合分数。
                    "agent_score": scores["hybrid_score"],
                    "llm_weight": scorer.llm_weight,
                    "scorer_model": scorer.model,
                    "collected_at": datetime.now(timezone.utc).isoformat(),
                }
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                completed.add(key)
                written += 1
                print(
                    f"[{written}] {task.dataset}/{task.task_id} / {agent.name} "
                    f"hybrid={scores['hybrid_score']:.4f}"
                )
    return written


def _read_completed_keys(output: Path) -> set[tuple[str, str, str, str]]:
    if not output.exists():
        return set()
    completed: set[tuple[str, str, str, str]] = set()
    with output.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if "hybrid_score" in row:
                    completed.add(
                        (
                            str(row["dataset"]),
                            str(row["split"]),
                            str(row["task_id"]),
                            str(row["agent_id"]),
                        )
                    )
            except (KeyError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"Invalid existing JSONL row {line_number}: {error}"
                ) from error
    return completed
