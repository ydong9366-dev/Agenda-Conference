"""Commit task-local experience only after a complete batch has finished."""

import copy
import asyncio
import json


def collect_memory_experience(graph, task, agents):
    if (getattr(graph, "memory_scope", "none") == "none"
            or getattr(graph, "last_execution_failures", [])):
        return []
    return [
        (task, node.role, copy.deepcopy(node.outputs), copy.deepcopy(node.last_prompt))
        for node in graph.nodes.values() if node.role in agents
    ]


async def commit_batch_memory_async(
    graph, experiences, temperature=None, max_concurrency=4
):
    if getattr(graph, "memory_scope", "none") == "none" or not experiences:
        return
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be positive")

    # Keep one ordered stream per role. Each role gets a private staged graph;
    # different roles can summarize concurrently without sharing mutable nodes.
    grouped = {}
    seen = set()
    for task, role, outputs, prompt in experiences:
        key = json.dumps([task, role, outputs, prompt], sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            grouped.setdefault(role, []).append((task, role, outputs, prompt))

    semaphore = asyncio.Semaphore(max_concurrency)

    async def update_role(role, role_experiences):
        staged = copy.deepcopy(graph, {id(graph.vgae): graph.vgae})
        nodes = {node.role: node for node in staged.nodes.values()}
        node = nodes[role]
        for task, _, outputs, prompt in role_experiences:
            node.outputs = copy.deepcopy(outputs)
            node.last_prompt = copy.deepcopy(prompt)
            async with semaphore:
                await asyncio.to_thread(
                    node.update_memorybank,
                    task,
                    staged.node_format_json.get(role, {}),
                    persist=False,
                    temperature=temperature,
                )
            # Ignore transient instance IDs when deduplicating collaboration records.
            for peer, records in node.cmemory_bank.items():
                unique = {}
                for record in records:
                    identity = ({k: v for k, v in record.items() if k != "peer_id"}
                                if isinstance(record, dict) else record)
                    unique[json.dumps(identity, sort_keys=True, ensure_ascii=False)] = record
                node.cmemory_bank[peer] = list(unique.values())[-32:]
        return role, staged.export_memory_state()[role]

    updates = await asyncio.gather(
        *(update_role(role, role_experiences)
          for role, role_experiences in grouped.items())
    )
    # Publish only after every role has completed successfully.
    graph.import_memory_state({role: state for role, state in updates})
    if graph.memory_scope == "persistent":
        graph.graph_update_memory()
    print(
        f"[BATCH MEMORY] committed={len(seen)} roles={len(grouped)} "
        f"scope={graph.memory_scope} concurrency={max_concurrency}",
        flush=True,
    )


def commit_batch_memory(graph, experiences, temperature=None, max_concurrency=4):
    """Synchronous compatibility wrapper for callers outside an event loop."""
    asyncio.run(commit_batch_memory_async(graph, experiences, temperature, max_concurrency))
