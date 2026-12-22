"""Single-round spatial edge interventions with frozen unaffected outputs."""

import asyncio
import copy
import random


def _topological_order(roles, edges):
    if len(set(roles)) != len(roles) or any(
        s not in roles or t not in roles or s == t for s, t in edges
    ):
        raise ValueError("Invalid roles or edges")
    order = []
    pending = list(roles)
    while pending:
        ready = [r for r in pending if all(s in order for s, t in edges if t == r)]
        if not ready:
            raise ValueError("Intervention would create a cycle")
        order.extend(ready)
        pending = [r for r in pending if r not in ready]
    return order


def intervention_plan(roles, edges, edge):
    edges = list(dict.fromkeys(tuple(e) for e in edges))
    edge = tuple(edge)
    _topological_order(roles, edges)
    operation = "remove" if edge in edges else "add"
    changed = [e for e in edges if e != edge] if operation == "remove" else edges + [edge]
    order = _topological_order(roles, changed)
    affected = {edge[1]}
    for role in order:
        if any(s in affected and t == role for s, t in changed):
            affected.add(role)
    return operation, changed, [r for r in order if r in affected]


def select_interventions(probabilities, roles, executed_edges, allowed_edges, top_k, rng=None):
    rng = random if rng is None else rng
    executed = {tuple(e) for e in executed_edges}
    _topological_order(roles, executed)
    pools = {"add": [], "remove": []}
    for i, source in enumerate(roles):
        for j, target in enumerate(roles):
            if i == j or (source, target) not in allowed_edges:
                continue
            try:
                operation, _, _ = intervention_plan(roles, executed, (source, target))
            except ValueError:
                continue
            pools[operation].append((float(probabilities[i][j]), i, j, source, target))
    selected = []
    while len(selected) < max(0, top_k) and any(pools.values()):
        pool = pools[rng.choice([op for op, rows in pools.items() if rows])]
        # Balance operation types, then mix uniform and uncertainty sampling.
        if rng.random() < 0.5:
            row = rng.choice(pool)
        else:
            distance = min(abs(row[0] - 0.5) for row in pool)
            row = rng.choice([row for row in pool if abs(row[0] - 0.5) == distance])
        pool.remove(row)
        selected.append(row)
    return selected


def execution_snapshot(node):
    return {"node_id": node.id, "outputs": copy.deepcopy(node.outputs),
            "prompt": copy.deepcopy(node.last_prompt)}


async def replay_intervention(pre_graph, baseline_graph, task_input, roles, edge, temperature,
                              *, edge_present=None):
    baseline = {n.role: n for n in baseline_graph.nodes.values() if n.role in roles}
    if set(baseline) != set(roles):
        raise ValueError("Missing baseline roles")
    edges = [(s, n.role) for s, node in baseline.items()
             for n in node.spatial_successors if n.role in baseline]
    operation, changed, affected = intervention_plan(roles, edges, edge)
    if edge_present is not None:
        edge = tuple(edge)
        changed = [e for e in edges if e != edge]
        if edge_present:
            changed.append(edge)
        order = _topological_order(roles, changed)
        affected = [r for r in order if r in affected]
        operation = "with_edge" if edge_present else "without_edge"
    if any(n.temporal_predecessors for n in [*baseline.values(), baseline_graph.decision_node]):
        raise ValueError("Local replay supports spatial communication only")
    # Copy the pre-task state, never the post-execution graph with autograd tensors.
    replay = copy.deepcopy(pre_graph, {id(pre_graph.vgae): pre_graph.vgae})
    nodes = {n.role: n for n in replay.nodes.values() if n.role in roles}
    for node in [*replay.nodes.values(), replay.decision_node]:
        node.spatial_predecessors = []
        node.spatial_successors = []
    for role, node in nodes.items():
        node.outputs = copy.deepcopy(baseline[role].outputs)
        node.last_prompt = copy.deepcopy(baseline[role].last_prompt)
        # Preserve baseline predecessor ordering; append only the new sender.
        for pred in baseline[role].spatial_predecessors:
            if (pred.role, role) in changed:
                nodes[pred.role].add_successor(node)
    if tuple(edge) in changed and tuple(edge) not in edges:
        nodes[edge[0]].add_successor(nodes[edge[1]])
    for pred in baseline_graph.decision_node.spatial_predecessors:
        if pred.role not in nodes:
            raise ValueError("Decision has a predecessor outside the selected team")
        nodes[pred.role].add_successor(replay.decision_node)
    if {n.role for n in replay.decision_node.spatial_predecessors} != set(roles):
        raise ValueError("Incomplete baseline decision inputs")
    result = {"operation": operation, "edge": list(edge), "remaining_edges": changed,
              "affected_roles": affected, "reused_roles": [r for r in roles if r not in affected],
              "failed_nodes": [], "execution": {},
              "baseline_execution": {r: execution_snapshot(n) for r, n in baseline.items()},
              "memory_before": {r: {"IMemory": copy.deepcopy(n.memory_bank),
                                     "CMemory": copy.deepcopy(getattr(n, "cmemory_bank", {}))}
                                for r, n in nodes.items()}}
    result["baseline_execution"]["decision"] = execution_snapshot(baseline_graph.decision_node)
    for role, node in [(r, nodes[r]) for r in affected] + [("decision", replay.decision_node)]:
        # A failed replay is not a negative label, and does not update memory.
        try:
            await asyncio.to_thread(node.execute, task_input, temperature=temperature)
        except Exception as error:
            result["failed_nodes"].append(role)
            result["error"] = str(error)
            return result
        result["execution"][role] = execution_snapshot(node)
        if (getattr(node, "last_execution_failed", False) or not node.outputs
                or any(o is None or not str(o).strip() or o == "None" for o in node.outputs)):
            result["failed_nodes"].append(role)
            return result
    result["answer"] = copy.deepcopy(replay.decision_node.outputs)
    return result


def confirmation_verdict(initial_delta, with_utility, without_utility):
    if initial_delta not in (-1, 1):
        raise ValueError("Confirmation requires an initial nonzero binary utility delta")
    if with_utility is None or without_utility is None:
        return {"status": "invalid", "delta": None, "label": None}
    delta = with_utility - without_utility
    if delta == initial_delta:
        return {"status": "confirmed", "delta": delta, "label": float(delta > 0)}
    return {"status": "tie" if delta == 0 else "conflict", "delta": delta, "label": None}


async def confirm_intervention(pre_graph, baseline_graph, task_input, roles, edge,
                               temperature, initial_delta, evaluate, *, arms=None, save_arm=None):
    if initial_delta not in (-1, 1):
        raise ValueError("Do not spend confirmation calls on initial ties")
    arms = {} if arms is None else arms
    for name, present in (("with_edge", True), ("without_edge", False)):
        if name not in arms:
            arm = await replay_intervention(
                pre_graph, baseline_graph, task_input, roles, edge, temperature,
                edge_present=present,
            )
            arm["utility"] = None if arm["failed_nodes"] else evaluate(arm["answer"])
            arms[name] = arm
            if save_arm is not None:
                save_arm(name, arm)
        if arms[name]["utility"] is None:
            break
    verdict = confirmation_verdict(initial_delta, arms.get("with_edge", {}).get("utility"),
                                   arms.get("without_edge", {}).get("utility"))
    return {**verdict, "initial_delta": initial_delta, "arms": arms,
            "protocol": "single_paired_local_confirmation_v1"}
