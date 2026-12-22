import json
from pathlib import Path
import tempfile
import unittest

from ExperimentDy.memoryarena_data import ROOT, load_manifest
from ExperimentDy.train_memoryarena_vgae import evaluation_keys


class EvaluationSubsetTests(unittest.TestCase):
    def setUp(self):
        self.manifest, self.groups = load_manifest(
            ROOT / "datasets/MemoryArena/splits/agenda_seed42_train25.json")
        self.path = ROOT / "datasets/MemoryArena/splits/agenda_test80_seed42.json"

    def test_fixed_80_complete_held_out_sessions(self):
        keys = evaluation_keys(self.manifest, self.groups, "test", self.path)
        self.assertEqual(sum(len(self.groups[k]["record"]["questions"]) for k in keys), 80)
        self.assertEqual(len({self.groups[k]["subset"] for k in keys}), 5)
        self.assertFalse(set(keys) & set(self.manifest["splits"]["train"]))
        self.assertEqual(len(keys), 13)

    def test_reject_wrong_split(self):
        with self.assertRaises(ValueError):
            evaluation_keys(self.manifest, self.groups, "validation", self.path)

    def test_reject_training_group(self):
        data = json.loads(self.path.read_text())
        data["group_ids"][0] = self.manifest["splits"]["train"][0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "subset.json"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                evaluation_keys(self.manifest, self.groups, "test", path)


if __name__ == "__main__":
    unittest.main()
