import json
import tempfile
import unittest
from pathlib import Path

from datasets.memoryarena_dataset import MemoryArenaDataset


class MemoryArenaDatasetTests(unittest.TestCase):
    def test_formats_preserve_groups_and_sessions(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        groups = [{"id": "second", "paper_name": "paper", "questions": ["q2", "q1"],
                   "answers": ["a2", "a1"], "backgrounds": ["b2", "b1"]},
                  {"id": "first", "questions": [], "answers": [], "backgrounds": []}]
        # Both groups have the same schema for the Parquet round trip.
        groups[1]["paper_name"] = "other"
        with tempfile.TemporaryDirectory() as tmp:
            for suffix in [".json", ".jsonl", ".parquet"]:
                with self.subTest(suffix=suffix):
                    path = Path(tmp) / ("data" + suffix)
                    if suffix == ".parquet":
                        pq.write_table(pa.Table.from_pylist(groups), path)
                    else:
                        text = (json.dumps(groups) if suffix == ".json" else
                                "\n".join(json.dumps(group) for group in groups))
                        path.write_text(text, encoding="utf-8")
                    data = MemoryArenaDataset(path)
                    self.assertEqual(len(data), 2)
                    self.assertEqual(list(data), groups)
                    sessions = list(data.reasoning_sessions(data[0]))
                    self.assertEqual([s["question"] for s in sessions], ["q2", "q1"])
                    self.assertEqual(sessions[0]["reference_answer"], "a2")
                    self.assertEqual(sessions[0]["background"], "b2")

    def test_misaligned_sessions_rejected(self):
        with self.assertRaises(ValueError):
            list(MemoryArenaDataset.reasoning_sessions(
                {"questions": ["q"], "answers": [], "backgrounds": ["b"]}))

    def test_non_object_records_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text('["invalid"]', encoding="utf-8")
            with self.assertRaises(ValueError):
                MemoryArenaDataset(path)


if __name__ == "__main__":
    unittest.main()
