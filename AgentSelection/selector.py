"""Agent selection based on predicted compatibility scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from AgentSelection.score_mlp.predict import CompatibilityScorePredictor


def top_k_select(
    scored_agents: Iterable[dict[str, Any]],
    k: int,
) -> list[dict[str, Any]]:
    """Select the k highest-scoring agents."""

    if k < 0:
        raise ValueError("k must be non-negative")
    agents = list(scored_agents)
    return sorted(
        agents,
        key=lambda agent: float(agent["compatibility_score"]),
        reverse=True,
    )[:k]


def greedy_marginal_select(
    scored_agents: Iterable[dict[str, Any]],
    max_agents: int,
    budget: float | None = None,
    min_gain: float = 0.0,
    target_utility: float | None = None,
    f2_weight: float = 0.0,
    capability_weights: Iterable[float] | None = None,
    min_relative_score: float = 0.70,
) -> list[dict[str, Any]]:
    """Select a small team using relevance first and coverage gains next.

    Compatibility scores are treated as task-agent matching scores, not as
    independent task-success probabilities. The first agent is the most
    compatible one. Subsequent agents are selected by their marginal gain in
    maximum relevance and, when available, soft capability coverage.
    """

    if max_agents < 0:
        raise ValueError("max_agents must be non-negative")
    if budget is not None and budget < 0:
        raise ValueError("budget must be non-negative")
    if min_gain < 0:
        raise ValueError("min_gain must be non-negative")
    if target_utility is not None and not 0.0 <= target_utility <= 1.0:
        raise ValueError("target_utility must be between 0 and 1")
    if not 0.0 <= f2_weight <= 1.0:
        raise ValueError("f2_weight must be between 0 and 1")
    if not 0.0 < min_relative_score <= 1.0:
        raise ValueError("min_relative_score must be in (0, 1]")

    remaining = list(scored_agents)
    selected: list[dict[str, Any]] = []
    compatibility_utility = 0.0
    coverage_utility = 0.0
    spent = 0.0
    weights = (
        np.asarray(list(capability_weights), dtype=float)
        if capability_weights is not None
        else None
    )
    if f2_weight > 0.0 and weights is None:
        raise ValueError("capability_weights are required when f2_weight is positive")
    if weights is not None:
        if len(weights) == 0 or np.any(weights < 0.0):
            raise ValueError("capability_weights must be non-negative and non-empty")
        weight_sum = float(weights.sum())
        if weight_sum <= 0.0:
            raise ValueError("capability_weights must have a positive sum")
        weights = weights / weight_sum
        coverage_failure = np.ones(len(weights), dtype=float)
    else:
        coverage_failure = None

    while remaining and len(selected) < max_agents:
        candidates: list[tuple[float, float, float, dict[str, Any]]] = []
        for index, agent in enumerate(remaining):
            compatibility_score = _bounded_score(agent.get("compatibility_score"))
            cost = float(agent.get("cost", 1.0))
            if cost <= 0.0:
                raise ValueError(f"Agent cost must be positive: {agent.get('agent_id')}")
            if budget is not None and spent + cost > budget:
                continue

            if not selected:
                # The first role is selected by direct task relevance only.
                marginal_gain = compatibility_score
            else:
                score_floor = max(0.30, min_relative_score * compatibility_utility)
                if compatibility_score < score_floor:
                    continue
                relevance_gain = max(compatibility_utility, compatibility_score) - compatibility_utility
                coverage_gain = 0.0
                if weights is not None:
                    coverage = np.asarray(agent.get("capability_coverage"), dtype=float)
                    if coverage.shape != weights.shape:
                        raise ValueError(
                            f"Invalid capability coverage for {agent.get('agent_id')}"
                        )
                    coverage_gain = float(np.sum(weights * coverage_failure * coverage))
                marginal_gain = (1.0 - f2_weight) * relevance_gain + f2_weight * coverage_gain
            candidates.append((marginal_gain / cost, marginal_gain, -index, agent))

        if not candidates:
            break
        _, marginal_gain, _, best_agent = max(candidates, key=lambda item: item[:3])
        # The first agent is always retained. Further agents need measurable
        # incremental relevance or capability coverage.
        if selected and marginal_gain < min_gain:
            break

        compatibility_score = _bounded_score(best_agent.get("compatibility_score"))
        cost = float(best_agent.get("cost", 1.0))
        compatibility_utility = max(compatibility_utility, compatibility_score)
        if weights is not None:
            coverage = np.asarray(best_agent["capability_coverage"], dtype=float)
            coverage_gain = float(np.sum(weights * coverage_failure * coverage))
            coverage_failure *= 1.0 - coverage
            coverage_utility += coverage_gain
        utility = (1.0 - f2_weight) * compatibility_utility + f2_weight * coverage_utility
        spent += cost
        selected_agent = dict(best_agent)
        selected_agent.update(
            {
                "marginal_gain": float(marginal_gain),
                "gain_per_cost": float(marginal_gain / cost),
                "utility_after_selection": float(utility),
                "compatibility_utility_after_selection": float(compatibility_utility),
                "coverage_utility_after_selection": float(coverage_utility),
                "cumulative_cost": float(spent),
            }
        )
        selected.append(selected_agent)
        remaining.remove(best_agent)
        if target_utility is not None and utility >= target_utility:
            break

    return selected


def score_agents_with_mlp(
    task_text: str,
    agents: Iterable[dict[str, Any]],
    predictor: CompatibilityScorePredictor,
) -> list[dict[str, Any]]:
    """Compute runtime cosine features and predict scores without an LLM call."""

    agent_list = list(agents)
    if not agent_list:
        return []
    descriptions = [str(agent["agent_description"]) for agent in agent_list]
    embeddings = predictor.preprocessor.encode([task_text, *descriptions])
    task_embedding = embeddings[0]
    agent_embeddings = embeddings[1:]
    task_norm = np.linalg.norm(task_embedding)
    agent_norms = np.linalg.norm(agent_embeddings, axis=1)
    cosine_scores = (agent_embeddings @ task_embedding) / (
        agent_norms * task_norm + 1e-12
    )
    cosine_scores = np.clip((1.0 + cosine_scores) / 2.0, 0.0, 1.0)
    prediction_inputs = [
        {**agent, "cosine_score": float(score)}
        for agent, score in zip(agent_list, cosine_scores)
    ]
    predictions = predictor.predict(task_text, prediction_inputs)
    return [
        {**agent, **prediction}
        for agent, prediction in zip(prediction_inputs, predictions)
    ]


def select_with_mlp(
    task_text: str,
    agents: Iterable[dict[str, Any]],
    predictor: CompatibilityScorePredictor,
    max_agents: int,
    budget: float | None = None,
    min_gain: float = 0.0,
    target_utility: float | None = None,
    coverage_model: Any | None = None,
    f2_weight: float = 0.0,
) -> list[dict[str, Any]]:
    agent_list = list(agents)
    scored_agents = score_agents_with_mlp(task_text, agent_list, predictor)
    capability_weights = None
    if coverage_model is not None:
        capability_weights, coverages = coverage_model.from_agent_scores(
            {
                str(agent["agent_id"]): float(agent["compatibility_score"])
                for agent in scored_agents
            }
        )
        coverage_by_agent = {
            agent_id: coverage
            for agent_id, coverage in zip(coverage_model.agent_ids, coverages)
        }
        for agent in scored_agents:
            coverage = coverage_by_agent[str(agent["agent_id"])]
            agent["capability_coverage"] = coverage.tolist()
    return greedy_marginal_select(
        scored_agents,
        max_agents=max_agents,
        budget=budget,
        min_gain=min_gain,
        target_utility=target_utility,
        f2_weight=f2_weight,
        capability_weights=capability_weights,
    )


def _bounded_score(value: Any) -> float:
    if value is None:
        raise ValueError("Missing compatibility_score")
    return float(np.clip(float(value), 0.0, 1.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Select agents with MLP scores.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--task-text", required=True)
    parser.add_argument("--agents-json", required=True)
    parser.add_argument("--max-agents", type=int, default=6)
    parser.add_argument("--budget", type=float, default=None)
    parser.add_argument("--min-gain", type=float, default=0.03)
    parser.add_argument("--target-utility", type=float, default=None)
    parser.add_argument("--capability-model", default=None)
    parser.add_argument("--f2-weight", type=float, default=0.0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    agents = json.loads(Path(args.agents_json).read_text(encoding="utf-8"))
    predictor = CompatibilityScorePredictor(args.model_dir, args.device)
    coverage_model = None
    if args.capability_model:
        from AgentSelection.coverage import CapabilityCoverageModel

        coverage_model = CapabilityCoverageModel.load(args.capability_model)
    selected = select_with_mlp(
        args.task_text,
        agents,
        predictor,
        max_agents=args.max_agents,
        budget=args.budget,
        min_gain=args.min_gain,
        target_utility=args.target_utility,
        coverage_model=coverage_model,
        f2_weight=args.f2_weight,
    )
    print(json.dumps(selected, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
