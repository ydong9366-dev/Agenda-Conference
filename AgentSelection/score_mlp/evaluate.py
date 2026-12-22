"""Regression and ranking metrics for compatibility-score prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    targets = np.asarray(targets, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    metrics: dict[str, Any] = {
        "mae": float(mean_absolute_error(targets, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(targets, predictions))),
        "r2": float(r2_score(targets, predictions)) if len(np.unique(targets)) > 1 else None,
    }
    if len(targets) > 1 and np.std(targets) > 0 and np.std(predictions) > 0:
        metrics["pearson"] = float(np.corrcoef(targets, predictions)[0, 1])
    else:
        metrics["pearson"] = None
    return metrics


def ranking_metrics(
    task_keys: list[str],
    targets: np.ndarray,
    predictions: np.ndarray,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    grouped: dict[str, list[int]] = {}
    for index, task_key in enumerate(task_keys):
        grouped.setdefault(task_key, []).append(index)
    result: dict[str, float] = {}
    for k in ks:
        target_means = []
        oracle_means = []
        overlap = []
        for indexes in grouped.values():
            predicted = sorted(indexes, key=lambda i: float(predictions[i]), reverse=True)[:k]
            oracle = sorted(indexes, key=lambda i: float(targets[i]), reverse=True)[:k]
            target_means.append(float(np.mean(targets[predicted])))
            oracle_means.append(float(np.mean(targets[oracle])))
            overlap.append(len(set(predicted) & set(oracle)) / max(1, min(k, len(indexes))))
        result[f"mean_target@{k}"] = float(np.mean(target_means))
        result[f"oracle_target@{k}"] = float(np.mean(oracle_means))
        result[f"ranking_overlap@{k}"] = float(np.mean(overlap))
    return result
