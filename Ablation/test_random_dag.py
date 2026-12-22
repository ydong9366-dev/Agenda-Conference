"""Offline checks: python -m unittest Ablation.test_random_dag."""

import unittest
from graphlib import TopologicalSorter

from Ablation.random_dag import sample_matched_dag


class RandomDAGTests(unittest.TestCase):
    def test_counts_and_acyclicity(self):
        for size in range(1, 7):
            roles = [str(i) for i in range(size)]
            for count in range(size * (size - 1) // 2 + 1):
                for seed in range(5):
                    edges = sample_matched_dag(roles, count, "task", seed)
                    self.assertEqual(len(set(edges)), count)
                    predecessors = {r: set() for r in roles}
                    for source, target in edges:
                        self.assertNotEqual(source, target)
                        predecessors[target].add(source)
                    self.assertEqual(set(TopologicalSorter(predecessors).static_order()), set(roles))

    def test_reproducible_independent_of_other_tasks(self):
        roles = ["a", "b", "c", "d"]
        expected = sample_matched_dag(roles, 3, "task", 42)
        sample_matched_dag(roles, 3, "other", 42)
        self.assertEqual(expected, sample_matched_dag(list(reversed(roles)), 3, "task", 42))
        self.assertGreater(len({tuple(sample_matched_dag(roles, 3, "task", seed))
                               for seed in range(10)}), 1)

    def test_invalid_counts(self):
        for count in (-1, 4):
            with self.assertRaises(ValueError):
                sample_matched_dag(["a", "b", "c"], count, "task", 42)


if __name__ == "__main__":
    unittest.main()
