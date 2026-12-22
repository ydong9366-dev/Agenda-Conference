from __future__ import annotations

import json
import math
from typing import Any, Dict, List

from PrePrune.llm.profile_embedding import get_sentence_embedding


MEMORY_STAT_DIM = 11
MEMORY_SEMANTIC_DIM = 384
MEMORY_SUMMARY_DIM = MEMORY_STAT_DIM + MEMORY_SEMANTIC_DIM


def _log1p(value: float) -> float:
    return float(math.log1p(max(float(value), 0.0)))


def _iter_memory_items(memory_bank: Any) -> List[Any]:
    if memory_bank is None:
        return []
    if isinstance(memory_bank, list):
        return memory_bank
    return [memory_bank]


def _collect_stats(value: Any, depth: int, stats: Dict[str, float]) -> None:
    stats["max_depth"] = max(stats["max_depth"], float(depth))

    if isinstance(value, dict):
        stats["dict_count"] += 1.0
        stats["key_count"] += float(len(value))
        for key, child in value.items():
            stats["string_chars"] += float(len(str(key)))
            _collect_stats(child, depth + 1, stats)
        return

    if isinstance(value, (list, tuple, set)):
        stats["list_count"] += 1.0
        stats["list_item_count"] += float(len(value))
        for item in value:
            _collect_stats(item, depth + 1, stats)
        return

    if isinstance(value, str):
        stats["string_leaf_count"] += 1.0
        stats["string_chars"] += float(len(value))
        return

    if isinstance(value, bool):
        stats["bool_leaf_count"] += 1.0
        stats["string_chars"] += float(len(str(value)))
        return

    if isinstance(value, (int, float)):
        stats["number_leaf_count"] += 1.0
        stats["string_chars"] += float(len(str(value)))
        return

    if value is not None:
        stats["other_leaf_count"] += 1.0
        stats["string_chars"] += float(len(str(value)))


def summarize_memory_bank(memory_bank: Any) -> Dict[str, float]:
    items = _iter_memory_items(memory_bank)
    stats: Dict[str, float] = {
        "has_memory": 1.0 if items else 0.0,
        "memory_item_count": float(len(items)),
        "dict_count": 0.0,
        "list_count": 0.0,
        "key_count": 0.0,
        "list_item_count": 0.0,
        "string_leaf_count": 0.0,
        "number_leaf_count": 0.0,
        "bool_leaf_count": 0.0,
        "other_leaf_count": 0.0,
        "string_chars": 0.0,
        "max_depth": 0.0,
    }

    for item in items:
        _collect_stats(item, 1, stats)

    return stats


def memory_bank_to_feature_vector(memory_bank: Any) -> List[float]:
    stats = summarize_memory_bank(memory_bank)
    statistic_features = [
        stats["has_memory"],
        _log1p(stats["memory_item_count"]),
        _log1p(stats["dict_count"]),
        _log1p(stats["list_count"]),
        _log1p(stats["key_count"]),
        _log1p(stats["list_item_count"]),
        _log1p(stats["string_leaf_count"]),
        _log1p(stats["number_leaf_count"] + stats["bool_leaf_count"]),
        _log1p(stats["other_leaf_count"]),
        _log1p(stats["string_chars"]),
        _log1p(stats["max_depth"]),
    ]
    items = _iter_memory_items(memory_bank)
    if not items:
        return statistic_features + [0.0] * MEMORY_SEMANTIC_DIM

    semantic_payload = items[-4:]
    memory_text = json.dumps(
        semantic_payload,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )[:4000]
    semantic_features = get_sentence_embedding(memory_text).reshape(-1).tolist()
    if len(semantic_features) != MEMORY_SEMANTIC_DIM:
        raise ValueError(
            "Unexpected memory embedding dimension: "
            f"expected {MEMORY_SEMANTIC_DIM}, got {len(semantic_features)}"
        )
    return statistic_features + [float(value) for value in semantic_features]


def imemory_to_feature_vector(imemory: Any) -> List[float]:
    return memory_bank_to_feature_vector(imemory)


def cmemory_to_feature_vector(cmemory: Any) -> List[float]:
    return memory_bank_to_feature_vector(cmemory)
