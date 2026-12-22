import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ExperimentDy.collect_specialized_communication import (
    collect, main, messages_for, prepare_plan,
)
from PrePrune.utils.answer_contract import ANSWER_CONTRACT


def response(answer="A"):
    return {"output": f"Checked the decisive premise.\nFINAL_ANSWER: {answer}",
            "cost": 1, "seconds": 0.1, "prompt_tokens": 10, "completion_tokens": 5}


def cache_fixture():
    return {"config": {"answer_contract": ANSWER_CONTRACT, "split": "train",
                       "memory": "none", "rounds": 1, "llm_name": "qwen-plus"},
            "tasks": {str(i): {"task": "Select the valid option.\nOption A: One\nOption B: Two",
                               "category": "test", "roles": ["Mathematician", "Physicist", "Chemist"],
                               "results": {"independent": {"correct_answer": "A", "answer": "B"}}}
                      for i in range(1, 6)}}


class SpecializedCommunicationTests(unittest.TestCase):
    def make_plan(self, root, limit=1):
        cache = root / "cache.json"
        cache.write_text(json.dumps(cache_fixture()), encoding="utf-8")
        config, jobs = prepare_plan(cache, limit)
        return cache, config, jobs

    def test_plan_does_not_select_by_correctness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache, config, jobs = self.make_plan(root, 4)
            content = cache_fixture()
            for task in content["tasks"].values():
                task["results"]["independent"] = {"correct_answer": "B", "answer": "A"}
            cache.write_text(json.dumps(content), encoding="utf-8")
            changed, _ = prepare_plan(cache, 4)
            self.assertEqual(config["jobs"], changed["jobs"])
            self.assertEqual(len(jobs), 4)
            self.assertTrue(all(len(j["roles"]) == 2 for j in jobs))
            self.assertNotEqual(config["baseline_sha256"], changed["baseline_sha256"])

    def test_messages_differ_only_by_available_report(self):
        job = {"task": "TASK", "roles": ["Mathematician", "Physicist"], "correct_answer": "A"}
        stages = {"derivation": {"output": "UNIQUE_DERIVATION"},
                  "checker_independent": {"output": "INDEPENDENT_CHECK"},
                  "checker_communication": {"output": "COMMUNICATION_CHECK"}}
        independent = messages_for("checker_independent", job, stages)
        communication = messages_for("checker_communication", job, stages)
        self.assertEqual(independent[0], communication[0])
        self.assertNotIn("UNIQUE_DERIVATION", independent[1]["content"])
        self.assertIn("UNIQUE_DERIVATION", communication[1]["content"])
        for arm in ("independent", "communication"):
            messages = messages_for(f"final_{arm}", job, stages)
            self.assertIn(stages[f"checker_{arm}"]["output"], messages[1]["content"])
            self.assertNotIn(stages[f"checker_{'communication' if arm == 'independent' else 'independent'}"]["output"],
                             messages[1]["content"])
            changed_truth = dict(job, correct_answer="B")
            self.assertEqual(messages, messages_for(f"final_{arm}", changed_truth, stages))

    def test_collect_five_calls_resume_zero_and_score_both_levels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, config, jobs = self.make_plan(root)
            output = root / "new.json"
            # Deriver A; independent checker/final B; communication checker/final A.
            with patch("ExperimentDy.collect_specialized_communication.call_model",
                       side_effect=[response(a) for a in ("A", "B", "B", "A", "A")]) as call:
                state = collect(config, jobs, output)
                self.assertEqual(call.call_count, 5)
            result = state["tasks"][jobs[0]["question_id"]]["result"]
            self.assertEqual(result["final_delta"], 1)
            self.assertEqual(result["receiver_delta"], 1)
            self.assertEqual(result["arm_costs"], {"independent": 3, "communication": 3})
            self.assertEqual(state["summary"]["recorded_collection_cost"], 5)
            with patch("ExperimentDy.collect_specialized_communication.call_model") as call:
                collect(config, jobs, output)
                call.assert_not_called()
                with self.assertRaises(ValueError):
                    collect(dict(config, protocol="changed"), jobs, output)

    def test_failure_does_not_become_wrong_answer_or_replay_completed_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, config, jobs = self.make_plan(root)
            output = root / "new.json"
            invalid = dict(response(), output="")
            with patch("ExperimentDy.collect_specialized_communication.call_model",
                       side_effect=[response(), invalid]):
                with self.assertRaises(RuntimeError):
                    collect(config, jobs, output)
            partial = json.loads(output.read_text(encoding="utf-8"))
            task = partial["tasks"][jobs[0]["question_id"]]
            self.assertEqual(set(task["stages"]), {"derivation"})
            self.assertNotIn("result", task)
            with patch("ExperimentDy.collect_specialized_communication.call_model",
                       side_effect=[response() for _ in range(4)]) as call:
                state = collect(config, jobs, output)
                self.assertEqual(call.call_count, 4)
            self.assertEqual(state["summary"]["invalid_calls"], 1)
            self.assertEqual(state["summary"]["recorded_calls"], 6)

    def test_dry_run_has_no_calls_or_output_and_old_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache, _, _ = self.make_plan(root)
            output = root / "new.json"
            with patch("ExperimentDy.collect_specialized_communication.call_model") as call:
                main(["--cache", str(cache), "--output", str(output), "--limit", "1", "--dry-run"])
                call.assert_not_called()
            self.assertFalse(output.exists())
            content = cache_fixture()
            content["config"]["split"] = "test"
            cache.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_plan(cache, 1)

    def test_changed_cached_message_is_rejected_without_live_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, config, jobs = self.make_plan(root)
            output = root / "new.json"
            with patch("ExperimentDy.collect_specialized_communication.call_model",
                       side_effect=[response() for _ in range(5)]):
                state = collect(config, jobs, output)
            stages = state["tasks"][jobs[0]["question_id"]]["stages"]
            stages["checker_independent"]["messages"][1]["content"] += "leaked report"
            output.write_text(json.dumps(state), encoding="utf-8")
            with patch("ExperimentDy.collect_specialized_communication.call_model") as call:
                with self.assertRaises(ValueError):
                    collect(config, jobs, output)
                call.assert_not_called()

    def test_arm_order_alternates_and_out_of_range_option_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, config, jobs = self.make_plan(root, 2)
            output = root / "new.json"
            with patch("ExperimentDy.collect_specialized_communication.call_model",
                       side_effect=[response() for _ in range(10)]):
                state = collect(config, jobs, output)
            for index, job in enumerate(jobs):
                first = state["tasks"][job["question_id"]]["attempts"][1]["stage"]
                self.assertEqual(first, "checker_independent" if index == 0 else "checker_communication")
            with patch("ExperimentDy.collect_specialized_communication.call_model", return_value=response("J")):
                with self.assertRaises(RuntimeError):
                    collect(config, jobs, root / "invalid.json")


if __name__ == "__main__":
    unittest.main()
