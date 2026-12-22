"""Deterministic task-local sampling of a DAG with a fixed edge count."""

import hashlib
import random


def sample_matched_dag(roles, edge_count, task, seed):
    roles = list(roles)
    if len(set(roles)) != len(roles):
        raise ValueError("Roles must be unique")
    if not 0 <= edge_count <= len(roles) * (len(roles) - 1) // 2:
        raise ValueError("Invalid DAG edge count")
    # Task text is the same identity used by the shared evaluator. Unlike
    # Python hash(), SHA-256 is stable across processes and task scheduling.
    digest = hashlib.sha256(f"{seed}\0{task}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    order = sorted(roles)
    rng.shuffle(order)
    candidates = [(source, target) for i, source in enumerate(order)
                  for target in order[i + 1:]]
    return rng.sample(candidates, edge_count)
