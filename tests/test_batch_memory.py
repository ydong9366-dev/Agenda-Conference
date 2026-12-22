import asyncio
import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ExperimentDy.batch_memory import collect_memory_experience, commit_batch_memory
from ExperimentDy.evaluate_mmlu import evaluate


class Node:
    role = "Agent"

    def __init__(self):
        self.memory = []
        self.outputs = []
        self.last_prompt = {}
        self.cmemory_bank = {}

    def update_memorybank(self, task, schema, persist, temperature):
        assert not persist
        if task == "fail":
            raise RuntimeError("summary failure")
        self.memory.append((task, self.outputs[0]))
        self.cmemory_bank.setdefault("Peer", []).append(
            {"task": task, "peer_id": "instance", "peer_output": "advice"})


class Model:
    def eval(self):
        pass


class Graph:
    memory_scope = "session"
    node_format_json = {}
    last_execution_failures = []
    events = []

    def __init__(self):
        self.nodes = {"Agent": Node()}
        self.vgae = Model()
        self.saved = 0

    def export_memory_state(self):
        return copy.deepcopy({k: (n.memory, n.cmemory_bank) for k, n in self.nodes.items()})

    def import_memory_state(self, state):
        for k, (memory, cmemory) in copy.deepcopy(state).items():
            self.nodes[k].memory, self.nodes[k].cmemory_bank = memory, cmemory

    def graph_update_memory(self):
        self.saved += 1

    async def node_run(self, data, agents, rounds, **kwargs):
        assert not kwargs["update_memory"]
        task = data["task"]
        self.events.append((task, copy.deepcopy(self.nodes["Agent"].memory)))
        await asyncio.sleep(.01 if task == "0" else 0)
        self.nodes["Agent"].outputs = ["A"]
        return ["A"], 0, np.zeros((1, 1))


class BatchMemoryTests(unittest.TestCase):
    def test_merge_same_role_and_persist_once(self):
        graph = Graph()
        graph.memory_scope = "persistent"
        experiences = []
        for task in ["one", "two"]:
            local = copy.deepcopy(graph)
            local.nodes["Agent"].outputs = [task]
            experiences.extend(collect_memory_experience(local, task, ["Agent"]))
        self.assertEqual(graph.nodes["Agent"].memory, [])
        commit_batch_memory(graph, experiences + experiences)
        self.assertEqual(graph.nodes["Agent"].memory, [("one", "one"), ("two", "two")])
        self.assertEqual(len(graph.nodes["Agent"].cmemory_bank["Peer"]), 2)
        self.assertEqual(graph.saved, 1)

    def test_exception_does_not_publish_partial_batch(self):
        graph = Graph()
        with self.assertRaises(RuntimeError):
            commit_batch_memory(graph, [("ok", "Agent", ["A"], {}),
                                        ("fail", "Agent", ["B"], {})])
        self.assertEqual(graph.nodes["Agent"].memory, [])
        self.assertEqual(graph.saved, 0)

    def test_failed_task_and_disabled_memory_are_excluded(self):
        graph = Graph()
        graph.last_execution_failures = ["Agent"]
        self.assertEqual(collect_memory_experience(graph, "x", ["Agent"]), [])
        graph.memory_scope = "none"
        commit_batch_memory(graph, [("x", "Agent", ["A"], {})])
        self.assertEqual(graph.nodes["Agent"].memory, [])


class BatchEvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_fixed_snapshot_barrier_and_next_batch_visibility(self):
        class Dataset:
            def __iter__(self):
                return iter([{"task": str(i)} for i in range(3)])

            record_to_input = staticmethod(lambda r: r)
            record_to_target_answer = staticmethod(lambda r: "SECRET")
            str_task_to_input = staticmethod(lambda t: {"task": t})
            postprocess_answer = staticmethod(lambda a: a[0])

        async def selector(tasks, domain):
            return {t: ["Agent"] for t in tasks}, {}, []

        graph = Graph()
        Graph.events = []
        grad_enabled = torch.is_grad_enabled()
        with patch("ExperimentDy.evaluate_mmlu.log_topology_trace"), patch(
            "ExperimentDy.evaluate_mmlu.extract_executed_edges", return_value=[]
        ):
            await evaluate(graph, Dataset(), selector, eval_batch_size=2)
        self.assertEqual(torch.is_grad_enabled(), grad_enabled)
        self.assertEqual(Graph.events[:2], [("0", []), ("1", [])])
        self.assertEqual(Graph.events[2], ("2", [("0", "A"), ("1", "A")]))
        self.assertEqual(graph.nodes["Agent"].memory,
                         [("0", "A"), ("1", "A"), ("2", "A")])
