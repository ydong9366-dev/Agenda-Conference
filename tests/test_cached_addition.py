import copy
import unittest

from ExperimentDy.ablate_cached_communication import addition_plan
from ExperimentDy.add_cached_communication import select_jobs


class CachedAdditionTests(unittest.TestCase):
    def test_only_receiver_is_replayed(self):
        self.assertEqual(addition_plan(["A", "B", "C"], [], ("C", "A")),
                         ([("C", "A")], ["A"]))

    def test_invalid_edges(self):
        for roles, edges, edge in [(["A", "B"], [("A", "B")], ("B", "A")),
                                   (["A", "B"], [], ("A", "A")),
                                   (["A", "B"], [], ("A", "C"))]:
            with self.assertRaises(ValueError):
                addition_plan(roles, edges, edge)

    def test_selection_is_reproducible_and_answer_independent(self):
        cache = {"config": {"split": "train", "memory": "none", "rounds": 1},
                 "tasks": {str(i): {"roles": ["A", "B", "C"], "results": {
                     "independent": {"execution": {}, "is_correct": True}}} for i in range(30)}}
        jobs = select_jobs(cache, 20, 42)
        altered = copy.deepcopy(cache)
        for task in altered["tasks"].values():
            task["results"]["independent"]["is_correct"] = False
        self.assertEqual(jobs, select_jobs(altered, 20, 42))
        self.assertEqual(len({j["question_id"] for j in jobs}), 20)
        self.assertTrue(all(j["source"] != j["target"] for j in jobs))


if __name__ == "__main__":
    unittest.main()
