import asyncio
import threading
import time
import unittest
from collections import Counter

import numpy as np
import torch

from PrePrune.graph.vgae_graph import Graph


class _Node:
    def __init__(self, role, action=None):
        self.id = self.role = role
        self.action = action
        self.outputs = []
        self.spatial_predecessors = []
        self.spatial_successors = []
        self.seen_inputs = []
        self.memory_updates = 0

    def add_successor(self, other, *args):
        self.spatial_successors.append(other)
        other.spatial_predecessors.append(self)

    def execute(self, task, **kwargs):
        received = [(node.role, list(node.outputs)) for node in self.spatial_predecessors]
        if any(not output for _, output in received):
            raise AssertionError("Predecessor has not produced an output")
        self.seen_inputs.append(received)
        if self.action:
            self.action(self.role)
        self.outputs = [self.role]

    def update_memory(self):
        pass

    def update_memorybank(self, *args, **kwargs):
        self.memory_updates += 1


class _Graph(Graph):
    def __init__(self, edges, actions=None):
        actions = actions or {}
        self.nodes = {role: _Node(role, actions.get(role)) for role in "ABCD"}
        self.decision_node = _Node("decision", actions.get("decision"))
        self.edges = edges
        self.memory_scope = "none"
        self.memory_layout = "global"
        self.memory_race_probe = self.detect_state_race = False
        self.node_format_json = {}

    def generate_spatial_logits(self, *args):
        pass

    def construct_spatial_connection(self, *args, **kwargs):
        self.clear_spatial_connection()
        for source, target in self.edges:
            self.nodes[source].add_successor(self.nodes[target])
        return torch.tensor(0.), np.zeros((4, 4))


class GraphSchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_serial_and_parallel_runs_receive_identical_predecessor_outputs(self):
        graphs = []
        for limit in (1, 4):
            graph = _Graph([("A", "C"), ("B", "D"), ("C", "D")])
            graph.memory_scope = "session"
            answer, _, _ = await graph.node_run(
                {"task": "question"}, list("ABCD"), num_rounds=2,
                update_memory=False, llm_semaphore=asyncio.Semaphore(limit),
            )
            self.assertEqual(answer, ["decision"])
            self.assertEqual(graph.last_execution_failures, [])
            for node in graph.nodes.values():
                self.assertEqual(len(node.seen_inputs), 2)
                self.assertEqual(node.memory_updates, 0)
            graphs.append(graph)
        for role in "ABCD":
            self.assertEqual(graphs[0].nodes[role].seen_inputs,
                             graphs[1].nodes[role].seen_inputs)
        self.assertEqual(graphs[0].decision_node.seen_inputs,
                         graphs[1].decision_node.seen_inputs)

    async def test_ready_successor_starts_before_unrelated_slow_node_finishes(self):
        release_b = threading.Event()
        started_c = threading.Event()
        started_d = threading.Event()
        graph = _Graph([("A", "C"), ("B", "D"), ("C", "D")], {
            "B": lambda _: release_b.wait(3),
            "C": lambda _: started_c.set(),
            "D": lambda _: started_d.set(),
        })
        run = asyncio.create_task(graph.node_run(
            {"task": "question"}, list("ABCD"), update_memory=False,
            llm_semaphore=asyncio.Semaphore(2),
        ))
        try:
            self.assertTrue(await asyncio.to_thread(started_c.wait, 1))
            self.assertFalse(started_d.is_set())
        finally:
            release_b.set()
            await run
        self.assertEqual(graph.nodes["C"].seen_inputs, [[("A", ["A"])]])
        self.assertEqual(graph.nodes["D"].seen_inputs, [[("B", ["B"]), ("C", ["C"])]])
        self.assertEqual(len(graph.decision_node.seen_inputs[0]), 4)
        self.assertEqual(graph.last_execution_failures, [])

    async def test_real_executor_respects_shared_limit_including_decision(self):
        lock = threading.Lock()
        active = peak = 0
        calls = Counter()

        def execute(role):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                calls[role] += 1
            time.sleep(.02)
            with lock:
                active -= 1

        semaphore = asyncio.Semaphore(2)
        graphs = [_Graph([], {role: execute for role in [*"ABCD", "decision"]})
                  for _ in range(2)]
        await asyncio.gather(*(graph.node_run(
            {"task": "question"}, list("ABCD"), num_rounds=2,
            update_memory=False, llm_semaphore=semaphore,
        ) for graph in graphs))
        self.assertEqual(peak, 2)
        self.assertEqual(active, 0)
        self.assertEqual(calls, Counter({"A": 4, "B": 4, "C": 4, "D": 4, "decision": 2}))
        self.assertTrue(all(not graph.last_execution_failures for graph in graphs))

    async def test_cancelled_call_holds_slot_until_blocking_worker_finishes(self):
        started = threading.Event()
        release = threading.Event()

        def execute(_):
            started.set()
            release.wait(3)

        graph = _Graph([], {"A": execute})
        semaphore = asyncio.Semaphore(1)
        run = asyncio.create_task(graph.node_run(
            {"task": "question"}, ["A"], update_memory=False,
            llm_semaphore=semaphore,
        ))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            run.cancel()
            await asyncio.sleep(.03)
            self.assertFalse(run.done())
            self.assertTrue(semaphore.locked())
        finally:
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await run
        self.assertFalse(semaphore.locked())
        self.assertEqual(graph.decision_node.seen_inputs, [])

    async def test_memory_writes_keep_layer_barrier(self):
        release_b = threading.Event()
        started_b = threading.Event()
        started_c = threading.Event()

        def execute_b(_):
            started_b.set()
            release_b.wait(3)

        graph = _Graph([("A", "C")], {"B": execute_b, "C": lambda _: started_c.set()})
        graph.memory_scope = "session"
        run = asyncio.create_task(graph.node_run({"task": "question"}, list("ABC")))
        try:
            self.assertTrue(await asyncio.to_thread(started_b.wait, 1))
            self.assertFalse(await asyncio.to_thread(started_c.wait, .05))
        finally:
            release_b.set()
            await run
        self.assertTrue(started_c.is_set())
        self.assertEqual([graph.nodes[role].memory_updates for role in "ABC"], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
