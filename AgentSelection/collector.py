"""Resumable collection of task-agent behavior data."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping

from AgentSelection.agent_runner import AgentRunner, AgentSpec
from AgentSelection.data_loader import TaskRecord


def collect_behavior_data(
    tasks: Iterable[TaskRecord],
    agents: Iterable[AgentSpec],
    runner: AgentRunner,
    output_path: str | Path,
    resume: bool = True,
    score_provider: Callable[[TaskRecord, list[AgentSpec]], Mapping[str, float]] | None = None,
) -> int:
    """Collect one JSONL row per task-agent pair and return row count."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = _read_completed_keys(output) if resume else set()
    agent_list = list(agents)
    written = 0

    with output.open("a", encoding="utf-8") as file:
        for task in tasks:
            pending_agents = [
                agent
                for agent in agent_list
                if (task.dataset, task.split, task.task_id, agent.agent_id) not in completed
            ]
            if not pending_agents:
                continue
            task_scores = score_provider(task, agent_list) if score_provider else {}
            for agent in pending_agents:
                key = (task.dataset, task.split, task.task_id, agent.agent_id)
                row = runner.run(
                    task,
                    agent,
                    agent_score=task_scores.get(agent.agent_id),
                    agent_score_source="task_agent_hybrid" if score_provider else None,
                )
                row["collected_at"] = datetime.now(timezone.utc).isoformat()
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                # 只有成功请求才标记为已完成，失败记录在下次运行时自动重试。
                if row["request_status"] == "success":
                    completed.add(key)
                written += 1
                print(
                    f"[{written}] {task.task_id} / {agent.name} "
                    f"status={row['request_status']} correct={row['agent_correct']}"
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
                if row.get("request_status") == "success":
                    completed.add(
                        (
                            str(row["dataset"]),
                            str(row["split"]),
                            str(row["task_id"]),
                            str(row["agent_id"]),
                        )
                    )
            except (KeyError, json.JSONDecodeError) as error:
                raise ValueError(f"Invalid existing JSONL row {line_number}: {error}") from error
    return completed
