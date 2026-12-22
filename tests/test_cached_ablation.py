import unittest

from ExperimentDy.ablate_cached_communication import replay_plan


class CachedAblationTests(unittest.TestCase):
    def test_single_edge_replays_receiver_only(self):
        self.assertEqual(replay_plan(["A", "B"], [("A", "B")], ("A", "B")),
                         ([], ["B"]))

    def test_descendants_replay_but_independent_branch_is_reused(self):
        edges = [("A", "B"), ("B", "C"), ("A", "D")]
        remaining, affected = replay_plan(["A", "B", "C", "D"], edges, ("A", "B"))
        self.assertEqual(affected, ["B", "C"])
        self.assertEqual(remaining, [("B", "C"), ("A", "D")])

    def test_invalid_graphs_are_rejected(self):
        with self.assertRaises(ValueError):
            replay_plan(["A", "B"], [("A", "B")], ("B", "A"))
        with self.assertRaises(ValueError):
            replay_plan(["A", "B"], [("A", "B"), ("B", "A")], ("A", "B"))


if __name__ == "__main__":
    unittest.main()
