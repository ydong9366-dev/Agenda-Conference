import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from ExperimentDy.recheck_hiker_case import load_case, run, schedule
from ExperimentDy.recheck_graph_policy_cases import execute_arm


def reference():
    roles = ["Lawyer", "Economist", "Philosopher"]
    return {"phase": "eval_agent_selection", "timestamp": "2026-09-19T20:01:16",
            "task": "A hiker was enjoying a journey. Options A, B, C.", "domain": "mmlupro",
            "selected_agents": roles, "correct_answer": "C",
            "extra": {"memory_scope": "none", "num_rounds": 1},
            "executed_edges": [{"source_role": s, "target_role": t,
                                "source_id": s, "target_id": t}
                               for s, t in [(roles[0], roles[1]), (roles[0], roles[2]), (roles[1], roles[2])]]}


def case_from_row(row):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.jsonl"
        path.write_text(json.dumps(row), encoding="utf-8")
        return load_case(path, "2026-09-19T20:01:16")


class HikerTests(unittest.IsolatedAsyncioTestCase):
    def test_fixed_schedule_and_source_validation(self):
        self.assertEqual(list(schedule()), [(0, "vgae"), (0, "no_comm"), (1, "no_comm"),
                                           (1, "vgae"), (2, "vgae"), (2, "no_comm")])
        case = case_from_row(reference())
        self.assertEqual(len(case["edges"]), 3)
        row = reference()
        row["extra"]["memory_scope"] = "session"
        with self.assertRaises(ValueError):
            case_from_row(row)
        row = reference()
        row["executed_edges"].pop()
        with self.assertRaises(ValueError):
            case_from_row(row)

    async def test_three_agents_fixed_prompts_and_no_communication(self):
        from PrePrune.llm.llm_registry import LLMRegistry

        case = case_from_row(reference())
        for edges in [case["edges"], []]:
            calls = []

            def gen(messages, **kwargs):
                calls.append(messages)
                return "C" if len(calls) == 4 else "Reasoning. FINAL_ANSWER: C"

            with patch.object(LLMRegistry, "get", return_value=SimpleNamespace(gen=gen)):
                arm = await execute_arm(case, edges)
            self.assertTrue(arm["valid"])
            self.assertEqual(len(calls), 4)
            for role in case["roles"]:
                info = arm["execution"][role]["prompt"]["spatial_info"]
                self.assertEqual(list(info), [s for s, t in edges if t == role])
            self.assertEqual(list(arm["execution"]["decision"]["prompt"]["spatial_info"]), case["roles"])

    async def test_six_calls_only_and_resume(self):
        state = {"config": {"case": case_from_row(reference())}, "results": {}}
        with tempfile.TemporaryDirectory() as directory:
            with patch("ExperimentDy.recheck_hiker_case.execute_arm", new_callable=AsyncMock) as execute:
                execute.side_effect = [{"valid": True, "answer": "C", "is_correct": True} for _ in range(6)]
                output = Path(directory) / "results.json"
                await run(state, output)
                await run(state, output)
                self.assertEqual(execute.await_count, 6)
                self.assertEqual(state["summary"]["vgae"]["valid"], 3)
                self.assertEqual(state["summary"]["no_comm"]["valid"], 3)

    async def test_failure_stops_and_is_not_retried(self):
        state = {"config": {"case": case_from_row(reference())}, "results": {}}
        with tempfile.TemporaryDirectory() as directory:
            with patch("ExperimentDy.recheck_hiker_case.execute_arm", new_callable=AsyncMock) as execute:
                execute.return_value = {"valid": False, "failed_nodes": ["Lawyer"]}
                for _ in range(2):
                    with self.assertRaises(RuntimeError):
                        await run(state, Path(directory) / "results.json")
                self.assertEqual(execute.await_count, 1)


if __name__ == "__main__":
    unittest.main()
