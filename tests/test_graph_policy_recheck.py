import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from ExperimentDy.recheck_graph_policy_cases import (
    execute_arm, run_recheck, schedule, select_cases, summarize,
)


def make_rows():
    rows = []
    for task, roles in [("law", ["Lawyer", "Philosopher"]), ("virus", ["Doctor", "Biologist"])]:
        for sample in range(2):
            s, t = roles if task == "law" or sample == 0 else list(reversed(roles))
            rows.append({
                "phase": "train_vgae_graph_policy", "timestamp": "2026-09-19T19:40:00",
                "domain": "mmlupro", "task": task, "selected_agents": roles,
                "answer": "F" if sample == 0 else "C", "correct_answer": "F",
                "is_correct": sample == 0,
                "executed_edges": [{"source_role": s, "target_role": t,
                                    "source_id": s + "_id", "target_id": t + "_id"}],
                "extra": {"sample_index": sample, "valid_group": True, "failed_nodes": [],
                          "graph_samples": 2, "llm_name": "qwen-plus", "llm_temperature": 0},
            })
    return rows


def cases_from_rows(rows):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        return select_cases(path, "2026-09-19T19:36:26", "2026-09-19T19:42:31",
                            ["Doctor", "Lawyer", "Philosopher", "Biologist"])


class SelectionTests(unittest.TestCase):
    def test_six_runs_and_counterbalanced_direction_order(self):
        cases = cases_from_rows(make_rows())
        runs = list(schedule(cases))
        self.assertEqual(len(runs), 6)
        virus = next(k for k, c in cases.items() if c["task"] == "virus")
        self.assertEqual([v for k, _, v in runs if k == virus], [0, 1, 1, 0])

    def test_invalid_or_changed_inputs_are_rejected(self):
        for mutate in [
            lambda r: r[0]["extra"].update(valid_group=False),
            lambda r: r[0]["extra"].update(llm_name="other"),
            lambda r: r[0].update(executed_edges=[]),
            lambda r: r[0].update(is_correct=False),
        ]:
            rows = make_rows()
            mutate(rows)
            with self.assertRaises(ValueError):
                cases_from_rows(rows)


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_prompts_receive_correct_edge_and_fixed_aggregation_order(self):
        from PrePrune.llm.llm_registry import LLMRegistry

        case = next(c for c in cases_from_rows(make_rows()).values() if c["task"] == "virus")
        for edge in case["variants"]:
            calls = []

            def gen(messages, **kwargs):
                calls.append((messages, kwargs))
                return "F" if len(calls) == 3 else "Reasoning.\nFINAL_ANSWER: F"

            with patch.object(LLMRegistry, "get", return_value=SimpleNamespace(gen=gen)):
                result = await execute_arm(case, edge)
            self.assertTrue(result["valid"])
            self.assertTrue(result["is_correct"])
            self.assertEqual(len(calls), 3)
            self.assertTrue(all(kwargs["temperature"] == 0 for _, kwargs in calls))
            source, target = edge[0]
            self.assertEqual(result["execution"][source]["prompt"]["spatial_info"], {})
            info = result["execution"][target]["prompt"]["spatial_info"]
            self.assertEqual(list(info), [case["node_ids"][source]])
            self.assertEqual(info[case["node_ids"][source]]["output"], "Reasoning.\nFINAL_ANSWER: F")
            decision_info = result["execution"]["decision"]["prompt"]["spatial_info"]
            self.assertEqual(list(decision_info), [case["node_ids"][r] for r in case["roles"]])
            for snapshot in result["execution"].values():
                self.assertEqual(snapshot["prompt"]["temporal_info"], {})

    async def test_empty_response_stops_without_downstream_calls(self):
        from PrePrune.llm.llm_registry import LLMRegistry

        case = next(iter(cases_from_rows(make_rows()).values()))
        calls = []

        def gen(*args, **kwargs):
            calls.append(1)
            return ""

        with patch.object(LLMRegistry, "get", return_value=SimpleNamespace(gen=gen)):
            result = await execute_arm(case, case["variants"][0])
        self.assertFalse(result["valid"])
        self.assertEqual(len(calls), 1)

    async def test_resume_skips_completed_arms_and_failure_is_preserved(self):
        cases = cases_from_rows(make_rows())
        state = {"config": {"cases": cases}, "results": {}}
        good = {"valid": True, "answer": "F", "is_correct": True}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            with patch("ExperimentDy.recheck_graph_policy_cases.execute_arm", new_callable=AsyncMock) as execute:
                execute.side_effect = [dict(good) for _ in range(6)]
                await run_recheck(state, path)
                await run_recheck(state, path)
                self.assertEqual(execute.await_count, 6)
            self.assertTrue(all(v["valid"] == 2 for c in summarize(state).values() for v in c["variants"]))
            state["results"] = {}
            with patch("ExperimentDy.recheck_graph_policy_cases.execute_arm", new_callable=AsyncMock) as execute:
                execute.return_value = {"valid": False, "failed_nodes": ["Doctor"]}
                with self.assertRaises(RuntimeError):
                    await run_recheck(state, path)
                with self.assertRaises(RuntimeError):
                    await run_recheck(state, path)
                self.assertEqual(execute.await_count, 1)
            self.assertFalse(next(iter(next(iter(state["results"].values())).values()))["valid"])


if __name__ == "__main__":
    unittest.main()
