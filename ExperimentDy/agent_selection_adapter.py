"""Adapt AgentSelection output to the existing VGAE experiment interface."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from AgentSelection.coverage import CapabilityCoverageModel
from AgentSelection.dataset_config import build_agent_specs
from AgentSelection.score_mlp.predict import CompatibilityScorePredictor
from AgentSelection.selector import select_with_mlp


class MMLUAgentSelector:
    """Select dataset-specific roles with the trained compatibility MLP."""

    def __init__(
        self,
        model_dir: str | Path,
        max_agents: int = 6,
        device: str = "auto",
        capability_model: str | Path | None = None,
        f2_weight: float = 0.5,
        budget: float | None = None,
        min_gain: float = 0.03,
        target_utility: float | None = None,
        max_concurrency: int = 4,
        dataset: str = "mmlu",
    ) -> None:
        if max_agents < 1:
            raise ValueError("max_agents must be positive")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")

        self.dataset = dataset
        _, agent_specs = build_agent_specs(dataset)
        self.agent_names = [agent.name for agent in agent_specs]
        self.agent_records = [
            {
                "agent_id": agent.agent_id,
                "agent_name": agent.name,
                "agent_description": agent.description,
                "cost": 1.0,
            }
            for agent in agent_specs
        ]
        self.predictor = CompatibilityScorePredictor(model_dir, device)
        if capability_model is None:
            default_capability_model = (
                Path(__file__).resolve().parents[1]
                / "models"
                / "agent_selection"
                / f"capability_{dataset}.pkl"
            )
            if default_capability_model.exists():
                capability_model = default_capability_model
        self.coverage_model = (
            CapabilityCoverageModel.load(capability_model)
            if capability_model
            else None
        )
        self.max_agents = max_agents
        self.f2_weight = f2_weight if self.coverage_model is not None else 0.0
        self.budget = budget
        self.min_gain = min_gain
        self.target_utility = target_utility
        self.max_concurrency = max_concurrency

    async def select_batch(
        self,
        tasks: Iterable[str],
        domain: str = "mmlu",
    ) -> Tuple[Dict[str, List[str]], Dict[str, List[float]], List[str]]:
        normalized_domain = domain.lower().replace("-", "")
        normalized_dataset = self.dataset.lower().replace("-", "")
        if normalized_domain != normalized_dataset:
            raise ValueError(
                f"Selector dataset is {self.dataset!r}, but domain is {domain!r}"
            )

        task_list = list(tasks)
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def select_one(task: str):
            async with semaphore:
                selected = await asyncio.to_thread(
                    select_with_mlp,
                    task,
                    self.agent_records,
                    self.predictor,
                    self.max_agents,
                    self.budget,
                    self.min_gain,
                    self.target_utility,
                    self.coverage_model,
                    self.f2_weight,
                )
                return task, selected

        results = await asyncio.gather(*(select_one(task) for task in task_list))
        task2agents: Dict[str, List[str]] = {}
        task2scores: Dict[str, List[float]] = {}
        all_agents = set()

        for task, selected in results:
            task2agents[task] = [item["agent_name"] for item in selected]
            task2scores[task] = [
                float(item["compatibility_score"]) for item in selected
            ]
            all_agents.update(task2agents[task])
            print(f"[AgentSelection] task={task[:40]!r}")
            print(f"  selected_count={len(task2agents[task])}")
            for item in selected:
                print(
                    f"  - {item['agent_name']:<25} : "
                    f"{float(item['compatibility_score']):.4f}"
                )

        return task2agents, task2scores, sorted(all_agents)

    async def __call__(
        self,
        tasks: Iterable[str],
        domain: str = "mmlu",
    ) -> Tuple[Dict[str, List[str]], Dict[str, List[float]], List[str]]:
        return await self.select_batch(tasks, domain)
