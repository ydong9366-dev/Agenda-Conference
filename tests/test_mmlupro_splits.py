import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ExperimentDy.mmlupro_splits import build_manifest, load_split, ROOT
from ExperimentDy.train_mmlu_vgae import _TaskSampler


class SplitTests(unittest.TestCase):
    def test_exported_test210_preserves_identity_and_rejects_changes(self):
        path = ROOT / "datasets/MMLU-Pro/test_210_15_per_category_seed42.csv"
        dataset = load_split("test", subset_csv=path)
        self.assertEqual(len(dataset), 210)
        self.assertEqual(dataset._total_df.category.value_counts().to_dict(),
                         dict.fromkeys(dataset._total_df.category.unique(), 15))
        self.assertEqual(dataset._total_df.category.nunique(), 14)
        self.assertEqual(dataset.manifest_hash, load_split("test").manifest_hash)
        with self.assertRaisesRegex(ValueError, "outside"):
            load_split("validation", subset_csv=path)
        with tempfile.TemporaryDirectory() as directory:
            changed = dataset._total_df.copy()
            changed.loc[0, "question"] = "Changed question"
            output = Path(directory) / "changed.csv"
            changed.to_csv(output, index=False)
            with self.assertRaisesRegex(ValueError, "differs"):
                load_split("test", subset_csv=output)

    def test_balanced_disjoint_reproducible_splits(self):
        frame = pd.DataFrame([
            {"question_id": category * 200 + i, "category": str(category)}
            for category in range(14) for i in range(150)
        ])
        manifest = build_manifest(frame, {0, 1})
        self.assertEqual(manifest, build_manifest(frame, {0, 1}))
        seen = {0, 1}
        for name, count in (("train", 25), ("validation", 10), ("test", 100)):
            ids = manifest["splits"][name]
            self.assertEqual(len(ids), count * 14)
            self.assertFalse(seen.intersection(ids))
            seen.update(ids)
            categories = frame.set_index("question_id").loc[ids].category.value_counts()
            self.assertTrue((categories == count).all())

    def test_insufficient_data_is_rejected(self):
        frame = pd.DataFrame({"question_id": [1], "category": ["math"]})
        with self.assertRaises(ValueError):
            build_manifest(frame, set())

    def test_resume_rejects_changed_ids_at_same_size(self):
        sampler = _TaskSampler.__new__(_TaskSampler)
        sampler.dataset = SimpleNamespace(
            split_metadata={"manifest_hash": "example", "split": "train"},
            _total_df=pd.DataFrame({"question_id": [1, 2]}),
        )
        identity = sampler.dataset_identity()
        sampler.dataset._total_df = pd.DataFrame({"question_id": [2, 1]})
        with self.assertRaisesRegex(RuntimeError, "question order changed"):
            sampler.load_state_dict({"dataset_identity": identity})


if __name__ == "__main__":
    unittest.main()
