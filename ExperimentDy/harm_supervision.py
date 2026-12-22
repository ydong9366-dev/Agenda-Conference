"""Grouped empirical harm targets for the original communication protocol."""

import math
import random


def harm_labels(records):
    labels = []
    for record in records:
        deltas = [item["delta"] for item in record["observations"]]
        harm_count = sum(delta < 0 for delta in deltas)
        keep_target = 1.0 - harm_count / len(deltas)
        record.update(harm_count=harm_count, observation_count=len(deltas),
                      keep_target=keep_target,
                      interpretation="empirical_no_observed_harm_not_helpfulness")
        labels.append((record["question_id"], record["source"], record["target"], keep_target))
    return labels


def split_harm_labels(labels):
    # Stratify questions, never individual edges. Choose the split before fitting.
    harmful = sorted({qid for qid, _, _, keep in labels if keep < 1})
    other = sorted({row[0] for row in labels} - set(harmful))
    if len(harmful) < 2 or len(other) < 2:
        raise ValueError("Need at least two harm-bearing and two other questions")
    rng = random.Random(42)
    rng.shuffle(harmful)
    rng.shuffle(other)
    holdout = set(harmful[:max(1, len(harmful) // 5)] + other[:max(1, len(other) // 5)])
    return ([row for row in labels if row[0] not in holdout],
            [row for row in labels if row[0] in holdout], holdout)


def harm_summary(rows):
    harmful = [r for r in rows if r["label"] < 1]
    other = [r for r in rows if r["label"] == 1]
    detected = sum(r["probability"] < 0.5 for r in harmful)
    removed = sum(r["probability"] < 0.5 for r in other)
    recall = detected / len(harmful) if harmful else None
    specificity = 1 - removed / len(other) if other else None
    losses = []
    for row in rows:
        p = min(1 - 1e-7, max(1e-7, row["probability"]))
        y = row["label"]
        losses.append(-y * math.log(p) - (1 - y) * math.log1p(-p))
    return {"edge_count": len(rows), "observed_harm_edges": len(harmful),
            "no_observed_harm_edges": len(other), "harm_detected": detected,
            "no_observed_harm_removed": removed, "harm_recall": recall,
            "harm_precision": detected / (detected + removed) if detected + removed else None,
            "no_observed_harm_retention": specificity,
            "balanced_accuracy": (recall + specificity) / 2
            if recall is not None and specificity is not None else None,
            "bce": sum(losses) / len(losses) if losses else None}


def harm_baselines(train, valid):
    # A small role-pair frequency classifier, smoothed toward train-only prevalence.
    prior = sum(row[3] for row in train) / len(train)
    pairs = {}
    for _, source, target, keep in train:
        pairs.setdefault((source, target), []).append(keep)
    result = {}
    for name in ("always_retain", "role_pair_frequency"):
        rows = []
        for qid, source, target, label in valid:
            values = pairs.get((source, target), [])
            p = 1.0 if name == "always_retain" else (sum(values) + prior) / (len(values) + 1)
            rows.append(dict(question_id=qid, source=source, target=target,
                             label=label, probability=p))
        result[name] = {"predictions": rows, "summary": harm_summary(rows)}
    return result
