import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from ExperimentDy.train_cached_vgae import load_labels, split_labels, prediction_summary
from PrePrune.utils.answer_contract import ANSWER_CONTRACT


class OfflineLabelsTests(unittest.TestCase):
    def test_metrics_do_not_hide_positive_failure(self):
        rows = [{"label": 1, "probability": 0.2}] + [{"label": 0, "probability": 0.1}] * 5
        result = prediction_summary(rows)
        self.assertEqual(result["positive_above_threshold"], 0)
        self.assertEqual(result["negative_below_threshold"], 5)
        self.assertEqual(prediction_summary([])["positive_count"], 0)

    def test_repeats_are_deduplicated_and_conflicts_withheld(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / 'cache.json'
            cache.write_text(json.dumps({"config": {"answer_contract": ANSWER_CONTRACT,
                "split": "train", "memory": "none", "rounds": 1}, "tasks": {
                    "1": {"roles": ["A", "B"], "results": {"independent": {"correct_answer": "A"}}}}}))
            digest = hashlib.sha256(cache.read_bytes()).hexdigest()
            dirs = []
            for index, answers in enumerate([('A', 'B'), ('A', 'B'), ('B', 'A')]):
                folder = root / str(index)
                folder.mkdir()
                dirs.append(folder)
                for name, operation, answer in zip(('addition', 'retry'), ('add', 'retry'), answers):
                    (folder / f'{name}_1.json').write_text(json.dumps({"config": {
                        "operation": operation, "baseline_sha256": digest,
                        "question_id": 1, "added_edge": ["A", "B"]}, "result": {
                            "correct_answer": "A", "added_answer": answer}}))
            self.assertEqual(load_labels(cache, dirs[:2])[1], [('1', 'A', 'B', 1)])
            self.assertEqual(load_labels([cache, cache], [dirs[0], dirs[0]])[2], 1)
            self.assertEqual(load_labels(cache, dirs)[1], [])
            records = []
            load_labels(cache, dirs, records)
            self.assertEqual(records[0]['reason'], 'mixed_repeats')
            other = root / 'other.json'
            content = json.loads(cache.read_text())
            content['config']['llm_name'] = 'different-model'
            other.write_text(json.dumps(content))
            with self.assertRaises(ValueError):
                load_labels([cache, other], dirs)
            (dirs[0] / 'retry_1.json').unlink()
            with self.assertRaises(ValueError):
                load_labels(cache, dirs[:1])

    def test_split_never_separates_edges_of_one_question(self):
        rows = [(str(q), s, t, y) for q in range(10)
                for s, t, y in [('A', 'B', 1), ('B', 'A', 0)]]
        train, valid, holdout = split_labels(rows)
        self.assertTrue(valid)
        self.assertFalse({r[0] for r in train} & {r[0] for r in valid})
        self.assertEqual({r[0] for r in valid}, holdout)
        self.assertEqual(split_labels(rows, True), (rows, [], set()))


if __name__ == '__main__':
    unittest.main()
