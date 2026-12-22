import copy
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ExperimentDy.online_edge_replay import (
    intervention_plan, select_interventions, replay_intervention, confirm_intervention, confirmation_verdict,
)


class PlanTests(unittest.TestCase):
    def test_addition_propagates_to_descendants_and_rejects_cycles(self):
        operation, edges, affected = intervention_plan(["A", "B", "C"], [("B", "C")], ("A", "B"))
        self.assertEqual(operation, "add")
        self.assertEqual(set(edges), {("A", "B"), ("B", "C")})
        self.assertEqual(affected, ["B", "C"])
        with self.assertRaises(ValueError):
            intervention_plan(["A", "B", "C"], [("A", "B"), ("B", "C")], ("C", "A"))

    def test_removal_keeps_other_edges_and_receiver_descendants(self):
        operation, edges, affected = intervention_plan(["A", "B", "C", "D"],
            [("A", "B"), ("B", "C"), ("D", "C")], ("A", "B"))
        self.assertEqual(operation, "remove")
        self.assertEqual(set(edges), {("B", "C"), ("D", "C")})
        self.assertEqual(affected, ["B", "C"])

    def test_selection_can_add_to_empty_graph_and_respects_masks(self):
        rows = select_interventions([[0, .1], [.9, 0]], ["A", "B"], [],
                                    {("A", "B")}, 1, random.Random(42))
        self.assertEqual(rows, [(.1, 0, 1, "A", "B")])

    def test_selection_excludes_cycles_and_self_edges_without_duplicates(self):
        rows = select_interventions([[.5]*3 for _ in range(3)], ["A", "B", "C"],
            [("A", "B"), ("B", "C")],
            {(s, t) for s in "ABC" for t in "ABC"}, 20, random.Random(42))
        pairs = [(r[3], r[4]) for r in rows]
        self.assertEqual(set(pairs), {("A", "B"), ("B", "C"), ("A", "C")})
        self.assertEqual(len(pairs), len(set(pairs)))


class FakeNode:
    def __init__(self, role):
        self.id = role
        self.role = role
        self.spatial_predecessors = []
        self.spatial_successors = []
        self.temporal_predecessors = []
        self.outputs = [role + "-cached"]
        self.last_prompt = {}
        self.memory_bank = ["before"]
        self.calls = 0
        self.fail = False

    def add_successor(self, node):
        self.spatial_successors.append(node)
        node.spatial_predecessors.append(self)

    def execute(self, task, temperature):
        self.calls += 1
        self.last_prompt = {"incoming": {n.role: list(n.outputs) for n in self.spatial_predecessors},
                            "memory": list(self.memory_bank), "temperature": temperature}
        self.last_execution_failed = self.fail
        self.outputs = [""] if self.fail else [self.role + "-new"]


def fixture():
    nodes = {r: FakeNode(r) for r in "ABCD"}
    graph = SimpleNamespace(nodes=nodes, decision_node=FakeNode("decision"), vgae=object())
    baseline = copy.deepcopy(graph)
    baseline.nodes["A"].add_successor(baseline.nodes["B"])
    baseline.nodes["B"].add_successor(baseline.nodes["C"])
    for r in "DCBA":
        baseline.nodes[r].add_successor(baseline.decision_node)
        baseline.nodes[r].memory_bank = ["after"]
    return graph, baseline


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_both_confirmation_arms_rerun_from_original_state(self):
        original, baseline = fixture()
        arms = {}
        for present in (True, False):
            arms[present] = await replay_intervention(
                original, baseline, {}, list("ABCD"), ("A", "B"), 0., edge_present=present,
            )
            self.assertEqual(arms[present]["affected_roles"], ["B", "C"])
            self.assertEqual(arms[present]["execution"]["C"]["prompt"]["incoming"], {"B": ["B-new"]})
            self.assertEqual(arms[present]["execution"]["B"]["prompt"]["memory"], ["before"])
        self.assertEqual(arms[True]["execution"]["B"]["prompt"]["incoming"], {"A": ["A-cached"]})
        self.assertEqual(arms[False]["execution"]["B"]["prompt"]["incoming"], {})

    async def test_only_receiver_descendants_and_decision_rerun(self):
        original, baseline = fixture()
        result = await replay_intervention(original, baseline, {}, list("ABCD"), ("A", "B"), 0.)
        self.assertEqual(result["affected_roles"], ["B", "C"])
        self.assertEqual(result["reused_roles"], ["A", "D"])
        self.assertEqual(result["failed_nodes"], [])
        self.assertEqual(result["execution"]["B"]["prompt"]["incoming"], {})
        self.assertEqual(result["execution"]["C"]["prompt"]["incoming"], {"B": ["B-new"]})
        self.assertEqual(result["execution"]["B"]["prompt"]["memory"], ["before"])
        inputs = result["execution"]["decision"]["prompt"]["incoming"]
        self.assertEqual(list(inputs), list("DCBA"))
        self.assertEqual(inputs["A"], ["A-cached"])
        self.assertEqual(inputs["C"], ["C-new"])
        self.assertTrue(all(n.calls == 0 for n in baseline.nodes.values()))
        self.assertEqual(original.nodes["B"].memory_bank, ["before"])

    async def test_addition_delivers_cached_sender_output(self):
        original, baseline = fixture()
        result = await replay_intervention(original, baseline, {}, list("ABCD"), ("D", "B"), 0.)
        self.assertEqual(result["operation"], "add")
        self.assertEqual(result["execution"]["B"]["prompt"]["incoming"],
                         {"A": ["A-cached"], "D": ["D-cached"]})

    async def test_failed_receiver_aborts_downstream_and_decision(self):
        original, baseline = fixture()
        original.nodes["B"].fail = True
        result = await replay_intervention(original, baseline, {}, list("ABCD"), ("A", "B"), 0.)
        self.assertEqual(result["failed_nodes"], ["B"])
        self.assertNotIn("decision", result["execution"])
        self.assertNotIn("C", result["execution"])

    async def test_each_intervention_starts_from_same_snapshot(self):
        original, baseline = fixture()
        await replay_intervention(original, baseline, {}, list("ABCD"), ("A", "B"), 0.)
        result = await replay_intervention(original, baseline, {}, list("ABCD"), ("D", "B"), 0.)
        self.assertEqual(result["execution"]["B"]["prompt"]["incoming"],
                         {"A": ["A-cached"], "D": ["D-cached"]})
        self.assertEqual(baseline.nodes["B"].outputs, ["B-cached"])
        self.assertEqual(baseline.nodes["B"].memory_bank, ["after"])

    async def test_temporal_input_is_rejected_before_execution(self):
        original, baseline = fixture()
        baseline.nodes["B"].temporal_predecessors = [baseline.nodes["A"]]
        with self.assertRaises(ValueError):
            await replay_intervention(original, baseline, {}, list("ABCD"), ("A", "B"), 0.)

    async def test_failed_decision_invalidates_intervention(self):
        original, baseline = fixture()
        original.decision_node.fail = True
        result = await replay_intervention(original, baseline, {}, list("ABCD"), ("A", "B"), 0.)
        self.assertEqual(result["failed_nodes"], ["decision"])
        self.assertNotIn("answer", result)


class ConfirmationTests(unittest.IsolatedAsyncioTestCase):
    def test_verdict_keeps_only_consistent_nonzero_directions(self):
        self.assertEqual(confirmation_verdict(1, 1, 0)["label"], 1)
        self.assertEqual(confirmation_verdict(-1, 0, 1)["label"], 0)
        for initial in (-1, 1):
            for utility in (0, 1):
                self.assertEqual(confirmation_verdict(initial, utility, utility)["status"], "tie")
                self.assertIsNone(confirmation_verdict(initial, utility, utility)["label"])
        self.assertEqual(confirmation_verdict(1, 0, 1)["status"], "conflict")
        self.assertEqual(confirmation_verdict(-1, 1, 0)["status"], "conflict")
        self.assertEqual(confirmation_verdict(1, None, 1)["status"], "invalid")

    async def test_confirmation_calls_each_arm_once_and_resumes_saved_arm(self):
        arms = {"with_edge": {"utility": 1.0}}
        saved = []
        with patch("ExperimentDy.online_edge_replay.replay_intervention",
                   return_value={"failed_nodes": [], "answer": ["B"]}) as replay:
            result = await confirm_intervention(None, None, {}, [], ("A", "B"), 0., 1,
                lambda raw: float(raw == ["A"]), arms=arms, save_arm=lambda n, a: saved.append(n))
            replay.assert_awaited_once()
            self.assertFalse(replay.call_args.kwargs["edge_present"])
            self.assertEqual(saved, ["without_edge"])
            self.assertEqual(result["status"], "confirmed")
            await confirm_intervention(None, None, {}, [], ("A", "B"), 0., 1,
                                       lambda raw: 0., arms=arms)
            self.assertEqual(replay.await_count, 1)

    async def test_invalid_first_arm_stops_without_retry(self):
        with patch("ExperimentDy.online_edge_replay.replay_intervention",
                   return_value={"failed_nodes": ["B"]}) as replay:
            result = await confirm_intervention(None, None, {}, [], ("A", "B"), 0., 1, lambda raw: 1.)
            self.assertEqual(result["status"], "invalid")
            self.assertIsNone(result["label"])
            replay.assert_awaited_once()

    async def test_initial_tie_never_spends_confirmation_calls(self):
        with patch("ExperimentDy.online_edge_replay.replay_intervention") as replay:
            with self.assertRaises(ValueError):
                await confirm_intervention(None, None, {}, [], ("A", "B"), 0., 0, lambda raw: 1.)
            replay.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
