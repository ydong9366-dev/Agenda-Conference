"""Random team selector with the same team size as the learned selector."""

from __future__ import annotations

import asyncio
import os
import random
from typing import Dict, Iterable, List, Tuple

from ExperimentDy.agent_selection_adapter import MMLUAgentSelector
from AgentSelection.selector import score_agents_with_mlp, top_k_select


class RandomMatchedAgentSelector(MMLUAgentSelector):
    """Replace each learned team with a random team of the same size.

    Team sizes come from the learned selector, while roles are sampled from
    the same dataset-specific candidate pool. The learned compatibility model
    is still used to provide node features for the sampled roles.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The shared adapter stores role metadata but not the cosine feature
        # required by the compatibility predictor. Keep this ablation
        # self-contained by supplying the neutral feature to both selectors.
        self.agent_records = [dict(agent, cosine_score=0.5) for agent in self.agent_records]
        self._rng = random.Random(int(os.environ.get("ABLATION_SEED", "42")))

    async def select_batch(
        self,
        tasks: Iterable[str],
        domain: str = "mmlu",
    ) -> Tuple[Dict[str, List[str]], Dict[str, List[float]], List[str]]:
        learned_agents, _, _ = await super().select_batch(tasks, domain)
        pool = list(self.agent_records)
        task_list = list(tasks)
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def random_one(task: str):
            async with semaphore:
                count = len(learned_agents[task])
                sampled = self._rng.sample(pool, count)
                # The predictor expects the cosine feature used during MLP
                # training. A neutral value avoids changing the comparison
                # through a second learned selection decision.
                scored = await asyncio.to_thread(
                    self.predictor.predict,
                    task,
                    [dict(agent, cosine_score=0.5) for agent in sampled],
                )
                return task, sampled, scored

        results = await asyncio.gather(*(random_one(task) for task in task_list))
        task2agents: Dict[str, List[str]] = {}
        task2scores: Dict[str, List[float]] = {}
        all_agents = set()
        for task, sampled, scored in results:
            task2agents[task] = [agent["agent_name"] for agent in sampled]
            task2scores[task] = [float(item["compatibility_score"]) for item in scored]
            all_agents.update(task2agents[task])
            print(f"[Ablation RandomMatched] task={task[:40]!r} count={len(sampled)}")
            print("  roles=" + ", ".join(task2agents[task]))
        return task2agents, task2scores, sorted(all_agents)


class MLPTopKMatchedAgentSelector(MMLUAgentSelector):
    """Choose the top MLP-scored roles, preserving learned team sizes."""

    async def select_batch(
        self,
        tasks: Iterable[str],
        domain: str = "mmlu",
    ) -> Tuple[Dict[str, List[str]], Dict[str, List[float]], List[str]]:
        learned_agents, _, _ = await super().select_batch(tasks, domain)
        task_list = list(tasks)
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def topk_one(task: str):
            async with semaphore:
                scored = await asyncio.to_thread(
                    score_agents_with_mlp, task, self.agent_records, self.predictor
                )
                selected = top_k_select(scored, len(learned_agents[task]))
                return task, selected

        results = await asyncio.gather(*(topk_one(task) for task in task_list))
        task2agents: Dict[str, List[str]] = {}
        task2scores: Dict[str, List[float]] = {}
        all_agents = set()
        for task, selected in results:
            task2agents[task] = [item["agent_name"] for item in selected]
            task2scores[task] = [float(item["compatibility_score"]) for item in selected]
            all_agents.update(task2agents[task])
            print(f"[Ablation MLPTopKMatched] task={task[:40]!r} count={len(selected)}")
            print("  roles=" + ", ".join(task2agents[task]))
        return task2agents, task2scores, sorted(all_agents)
