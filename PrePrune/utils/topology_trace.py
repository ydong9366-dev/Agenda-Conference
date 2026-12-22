import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from PrePrune.utils.const import GDesigner_ROOT
from PrePrune.utils.globals import CompletionTokens, Cost, PromptTokens


_TRACE_LOCK = threading.Lock()


def _trace_enabled() -> bool:
    return os.getenv("AGENDA_TRACE_TOPOLOGY", "1").lower() not in {"0", "false", "no"}


def _trace_path() -> Path:
    configured = os.getenv("AGENDA_TOPOLOGY_TRACE_FILE")
    if configured:
        return Path(configured)

    date_key = datetime.now().strftime("%Y%m%d")
    return GDesigner_ROOT / "result" / "topology_traces" / f"{date_key}.jsonl"


def _to_jsonable(value: Any) -> Any:
    if torch is not None and isinstance(value, torch.Tensor):
        return _to_jsonable(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


def extract_executed_edges(graph: Any, active_roles: Optional[Iterable[str]] = None) -> List[Dict[str, str]]:
    active_role_set = set(active_roles or [])
    edges = []

    for source_id, source_node in getattr(graph, "nodes", {}).items():
        source_role = getattr(source_node, "role", source_id)
        if active_role_set and source_role not in active_role_set:
            continue

        for target_node in getattr(source_node, "spatial_successors", []):
            target_id = getattr(target_node, "id", "")
            target_role = getattr(target_node, "role", target_id)
            if active_role_set and target_role not in active_role_set:
                continue
            edges.append(
                {
                    "source_id": source_id,
                    "source_role": source_role,
                    "target_id": target_id,
                    "target_role": target_role,
                }
            )

    return edges


def log_topology_trace(
    *,
    phase: str,
    domain: str,
    task: str,
    selected_agents: List[str],
    agent_scores: Optional[List[float]] = None,
    edge_prob_matrix: Any = None,
    executed_edges: Optional[List[Dict[str, str]]] = None,
    answer: Optional[str] = None,
    correct_answer: Optional[str] = None,
    is_correct: Optional[bool] = None,
    cost_delta: Optional[float] = None,
    prompt_tokens_delta: Optional[float] = None,
    completion_tokens_delta: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    if not _trace_enabled():
        return

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "phase": phase,
        "domain": domain,
        "task": task,
        "selected_agents": selected_agents,
        "agent_scores": agent_scores or [],
        "edge_prob_matrix": edge_prob_matrix,
        "executed_edges": executed_edges or [],
        "answer": answer,
        "correct_answer": correct_answer,
        "is_correct": is_correct,
        "cost_delta": cost_delta,
        "prompt_tokens_delta": prompt_tokens_delta,
        "completion_tokens_delta": completion_tokens_delta,
        "cost_total": Cost.instance().value,
        "prompt_tokens_total": PromptTokens.instance().value,
        "completion_tokens_total": CompletionTokens.instance().value,
        "extra": extra or {},
    }

    path = _trace_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    with _TRACE_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_to_jsonable(payload), ensure_ascii=False) + "\n")
