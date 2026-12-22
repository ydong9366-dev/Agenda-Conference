import unittest
from ExperimentDy.memoryarena_data import load_manifest


class MathPhysSplitTests(unittest.TestCase):
    def test_only_math_phys_and_complete_group_counts(self):
        manifest, groups = load_manifest(
            "datasets/MemoryArena/splits/agenda_mathphys_seed42.json")
        self.assertEqual(set(manifest["splits"]), {"train", "validation", "test"})
        for keys in manifest["splits"].values():
            self.assertTrue(all(groups[k]["subset"] in {
                "formal_reasoning_math", "formal_reasoning_phys"} for k in keys))
        self.assertEqual(sum(len(groups[k]["record"]["questions"])
                             for k in manifest["splits"]["train"]), 11)
        self.assertEqual(sum(len(groups[k]["record"]["questions"])
                             for k in manifest["splits"]["validation"]), 82)
        self.assertEqual(sum(len(groups[k]["record"]["questions"])
                             for k in manifest["splits"]["test"]), 59)


if __name__ == "__main__":
    unittest.main()
