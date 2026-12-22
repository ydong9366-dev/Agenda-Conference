import unittest

from ExperimentDy.memoryarena_selection import internal_group_validation


class InternalValidationTests(unittest.TestCase):
    def test_split_keeps_groups_intact(self):
        rows = []
        for group in ("formal_reasoning_math:22", "formal_reasoning_phys:18",
                      "formal_reasoning_math:13", "formal_reasoning_phys:5"):
            for session in range(2):
                for agent in range(5):
                    rows.append({"task_id": f"{group}:{session}", "agent_id": str(agent)})
        train, validation, ids = internal_group_validation(rows, seed=42)
        self.assertEqual(len(ids), 1)
        self.assertTrue(train and validation)
        self.assertTrue(
            {r["task_id"].rsplit(":", 1)[0] for r in train}.isdisjoint(
                {r["task_id"].rsplit(":", 1)[0] for r in validation}))


if __name__ == "__main__":
    unittest.main()
