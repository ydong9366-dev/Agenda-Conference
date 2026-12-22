"""Estimate stable agent prior scores from previously collected records."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable


def load_prior_scores(
    paths: Iterable[str | Path],
    prior_mean: float = 0.5,
    prior_strength: float = 2.0,
) -> dict[str, float]:
    """Return smoothed historical accuracy for each agent."""

    if not 0.0 <= prior_mean <= 1.0:
        raise ValueError("prior_mean must be between 0 and 1")
    if prior_strength < 0.0:
        raise ValueError("prior_strength must be non-negative")

    correct = defaultdict(float)
    evaluated = defaultdict(float)
    for path_value in paths:
        path = Path(path_value)
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSONL row {path}:{line_number}: {error}") from error
                if row.get("request_status") != "success":
                    continue
                if row.get("evaluation_status") not in {"passed", "failed"}:
                    continue
                agent_id = row.get("agent_id")
                if not agent_id:
                    continue
                correct[str(agent_id)] += int(row.get("agent_correct", 0) == 1)
                evaluated[str(agent_id)] += 1

    return {
        agent_id: (correct[agent_id] + prior_strength * prior_mean)
        / (count + prior_strength)
        for agent_id, count in evaluated.items()
    }
