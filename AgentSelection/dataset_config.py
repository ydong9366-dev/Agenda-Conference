"""Dataset aliases and dataset-specific agent-pool construction."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from PrePrune.prompt import PromptSetRegistry

from AgentSelection.agent_runner import AgentSpec


DATASET_ALIASES = {
    "mmlu": "mmlu",
    "mmlu-pro": "mmlupro",
    "mmlupro": "mmlupro",
    "gsm8k": "gsm8k",
    "gsm-8k": "gsm8k",
    "humaneval": "humaneval",
    "human-eval": "humaneval",
    "memoryarena": "memoryarena",
    "memory-arena": "memoryarena",
    "memoryarena-mathphys": "memoryarena_mathphys",
    "memoryarena_mathphys": "memoryarena_mathphys",
}


def normalize_dataset_name(dataset: str) -> str:
    """Return the canonical name used by the prompt-set registry."""

    normalized = dataset.strip().lower().replace("_", "-")
    try:
        return DATASET_ALIASES[normalized]
    except KeyError as error:
        supported = ", ".join(sorted(DATASET_ALIASES))
        raise ValueError(f"Unsupported dataset '{dataset}'. Supported names: {supported}") from error


def build_agent_specs(
    dataset: str,
    prior_scores: Optional[Mapping[str, Any]] = None,
    prompt_set_name: Optional[str] = None,
) -> tuple[Any, list[AgentSpec]]:
    """Build the candidate pool belonging to one dataset."""

    canonical_dataset = normalize_dataset_name(dataset)
    registry_name = prompt_set_name or canonical_dataset
    prompt_set = PromptSetRegistry.get(registry_name)
    agent_names, descriptions = prompt_set.split_role_label()
    prior_scores = prior_scores or {}
    agents = []
    for index, (name, description) in enumerate(zip(agent_names, descriptions)):
        agent_id = f"{registry_name}_{index}"
        has_prior = agent_id in prior_scores
        agents.append(
            AgentSpec(
                agent_id=agent_id,
                name=name,
                description=description,
                score=float(prior_scores.get(agent_id, 0.5)),
                score_source="historical" if has_prior else "neutral_default",
            )
        )
    return prompt_set, agents
