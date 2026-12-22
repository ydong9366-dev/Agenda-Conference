import json
from pathlib import Path
import tempfile
import unittest

from ExperimentDy.confirm_cached_interventions import decision_answer, select_cases


def trace_row(operation="remove", baseline="A", changed="B", delta=1):
    return {"timestamp": "2026-09-19T18:22:36", "phase": "train_vgae_iterative",
            "domain": "mmlupro", "answer": baseline, "correct_answer": "A",
            "extra": {"num_rounds": 1, "intervention_protocol": "local_add_remove_v1",
                      "communication_values": [{"operation": operation, "delta": delta,
                          "replay": {"answer": [changed], "baseline_execution": {
                              "decision": {"outputs": [baseline]}}}}]}}


class CachedConfirmationTests(unittest.TestCase):
    def load(self, rows):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            return select_cases(path, "2026-09-19T18:22:36", "2026-09-19T18:28:11")

    def test_decision_parser_rejects_invalid_answers(self):
        self.assertEqual(decision_answer(["A"]), "A")
        self.assertEqual(decision_answer(["reasoning\nFINAL_ANSWER: B"]), "B")
        self.assertEqual(decision_answer(["API failure"]), "")
        self.assertEqual(decision_answer([]), "")

    def test_selection_deduplicates_and_excludes_initial_ties(self):
        row = trace_row()
        self.assertEqual(len(self.load([row, row, trace_row(changed="A", delta=0)])), 1)

    def test_addition_sign_and_inconsistent_records(self):
        self.assertEqual(len(self.load([trace_row("add", "B", "A", 1)])), 1)
        with self.assertRaises(ValueError):
            self.load([trace_row(delta=-1)])

    def test_already_confirmed_cases_are_not_repeated(self):
        row = trace_row()
        row["extra"]["communication_values"][0]["confirmation"] = {"status": "conflict"}
        with self.assertRaisesRegex(ValueError, "No unconfirmed"):
            self.load([row])


if __name__ == "__main__":
    unittest.main()
