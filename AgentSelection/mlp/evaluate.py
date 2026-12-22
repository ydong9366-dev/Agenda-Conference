"""Evaluation utilities for the success probability predictor."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score


def classification_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    """Return classification and probability-calibration metrics."""

    predictions = (probabilities >= 0.5).astype(np.int64)
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
    }
    metrics["roc_auc"] = (
        float(roc_auc_score(labels, probabilities))
        if len(np.unique(labels)) == 2
        else None
    )
    return metrics


def ranking_metrics(
    task_keys: list[str],
    labels: np.ndarray,
    scores: np.ndarray,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    """Measure whether high-scoring agents contain successful agents."""

    grouped: dict[str, list[int]] = {}
    for index, task_key in enumerate(task_keys):
        grouped.setdefault(task_key, []).append(index)

    result: dict[str, float] = {}
    for k in ks:
        selected_accuracy = []
        hit_rate = []
        for indexes in grouped.values():
            ranked = sorted(indexes, key=lambda index: float(scores[index]), reverse=True)
            selected = ranked[:k]
            selected_accuracy.append(float(np.mean(labels[selected])))
            hit_rate.append(float(np.max(labels[selected])))
        result[f"selected_accuracy@{k}"] = float(np.mean(selected_accuracy))
        result[f"hit_rate@{k}"] = float(np.mean(hit_rate))
    return result
