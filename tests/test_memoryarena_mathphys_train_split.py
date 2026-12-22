import unittest

from ExperimentDy.memoryarena_data import load_manifest


class MathPhysTrainSplitTests(unittest.TestCase):
    def test_validation_can_be_empty_and_train_is_expanded(self):
        manifest, groups = load_manifest(
            "datasets/MemoryArena/splits/agenda_mathphys_train14_seed42.json")
        self.assertEqual(len(manifest["splits"]["train"]), 14)
        self.assertEqual(len(manifest["splits"]["validation"]), 0)
        self.assertEqual(len(manifest["splits"]["test"]), 8)
        allowed = {"formal_reasoning_math", "formal_reasoning_phys"}
        for split in ("train", "test"):
            self.assertTrue(all(groups[key]["subset"] in allowed
                                for key in manifest["splits"][split]))
        self.assertEqual(sum(len(groups[key]["record"]["questions"])
                             for key in manifest["splits"]["train"]), 93)
        self.assertEqual(sum(len(groups[key]["record"]["questions"])
                             for key in manifest["splits"]["test"]), 59)


if __name__ == "__main__":
    unittest.main()
