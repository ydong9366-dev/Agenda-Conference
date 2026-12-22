import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ExperimentDy.humaneval_dataset import HumanEvalExperimentDataset
from PrePrune.tools.coding.python_executor import PyExecutor


def record(task_id="HumanEval/0", name="inc"):
    return {
        "task_id": task_id, "prompt": f"def {name}(x):\n    \"\"\"Add one.\"\"\"\n",
        "entry_point": name,
        "test": "def check(candidate):\n    assert candidate(1) == 2\n",
    }


class HumanEvalExecutionTests(unittest.TestCase):
    def test_prompt_imports_and_split_blocks(self):
        dataset = HumanEvalExperimentDataset.__new__(HumanEvalExperimentDataset)
        dataset.evaluation_timeout = 2
        task = {**record(), "prompt":
                'from typing import List\ndef inc(x):\n    """Add one."""\n'}
        answers = [
            'def inc(x: List[int]):\n    return x + 1',
            '```python\nfrom typing import List\n```\n'
            '```python\ndef helper(xs: List[int]): return xs[0] + 1\n```\n'
            '```python\ndef inc(x): return helper([x])\n```',
            'from __future__ import annotations\ndef inc(x): return x + 1',
        ]
        for answer in answers:
            with self.subTest(answer=answer):
                result, details = dataset.evaluate_answer_with_details(answer, task)
                self.assertTrue(result[2], details)
                self.assertEqual(details["raw_answer"], answer)
                self.assertIsNone(details["evaluation_error"])

    def test_failure_details_and_ambiguous_answers(self):
        dataset = HumanEvalExperimentDataset.__new__(HumanEvalExperimentDataset)
        dataset.evaluation_timeout = 2
        code = 'def inc(x): return 99'
        result, details = dataset.evaluate_answer_with_details([code], record())
        self.assertFalse(result[2])
        self.assertIn("AssertionError", details["evaluation_error"])
        self.assertEqual(details["extracted_code"], code)
        for answer in ('```python\ndef inc(x): return 99\n```\n'
                       '```python\ndef inc(x): return x+1\n```',
                       '```javascript\nfunction inc(x) { return x+1; }\n```'):
            self.assertFalse(dataset.evaluate_answer(answer, record())[2])

    def test_official_timeout_and_invalid_tests_fail(self):
        dataset = HumanEvalExperimentDataset.__new__(HumanEvalExperimentDataset)
        dataset.evaluation_timeout = 0.2
        self.assertFalse(dataset.evaluate_answer("def inc(x):\n    while True: pass", record())[2])
        for test in ("pass", "def check(:"):
            self.assertFalse(dataset.evaluate_answer(
                "def inc(x): return 2", {**record(), "test": test})[2])

    def test_final_code_fence_preserves_leading_characters(self):
        from PrePrune.agents.final_decision import FinalWriteCode
        from PrePrune.llm.llm_registry import LLMRegistry
        import PrePrune.prompt.humaneval_prompt_set
        code = "n = 1\ndef inc(x): return x+n"
        with patch.object(LLMRegistry, "get", return_value=Mock()):
            node = FinalWriteCode(domain="humaneval", llm_name="mock")
            _, prompt = node._process_inputs(
                {"task": 'def inc(x):\n    """\n    >>> inc(1)\n    2\n    """'},
                {"agent": {"role": "Programming Expert", "output": f"```python\n{code}\n```"}}, {},
            )
        self.assertIn("Whether it passes internal testing? True", prompt)

    def test_early_exit_cannot_pass_official_tests(self):
        dataset = HumanEvalExperimentDataset.__new__(HumanEvalExperimentDataset)
        dataset.evaluation_timeout = 2
        for exit_code in ("import sys\nsys.exit(0)", "import os\nos._exit(0)"):
            with self.subTest(exit_code=exit_code):
                code = exit_code + "\ndef inc(x):\n    return 0"
                self.assertFalse(dataset.evaluate_answer(code, record())[2])

    def test_internal_tests_isolate_candidates(self):
        executor = PyExecutor()
        self.assertTrue(executor.execute(
            "def he_helper(x): return x+1\ndef inc(x): return he_helper(x)",
            ["assert inc(1) == 2"],
        )[0])
        self.assertFalse(executor.execute(
            "def inc(x): return he_helper(x)", ["assert inc(1) == 2"],
        )[0])

    def test_internal_exit_and_empty_tests_do_not_pass(self):
        executor = PyExecutor()
        self.assertFalse(executor.execute("import sys\nsys.exit(0)", ["assert False"])[0])
        self.assertFalse(executor.execute("def inc(x): return 0", [])[0])

    def test_internal_infinite_loop_times_out_in_outer_process(self):
        # Bound this regression test even with the old non-terminating thread executor.
        import subprocess
        import sys
        script = (
            "from PrePrune.tools.coding.python_executor import PyExecutor; "
            "r=PyExecutor().execute('while True: pass', ['assert True'], timeout=0.2); "
            "assert not r[0] and 'TIMEOUT' in r[1]; print('FINISHED')"
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True,
                                text=True, timeout=8)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("FINISHED", result.stdout)


class HumanEvalIsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def dataset(self, name, rows):
        path = Path(self.tmp.name) / name
        path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        return HumanEvalExperimentDataset(path)

    def test_resume_checks_content_order_and_tests(self):
        from ExperimentDy.train_mmlu_vgae import _TaskSampler
        rows = [record(), record("HumanEval/1", "other")]
        state = _TaskSampler(self.dataset("train.jsonl", rows)).state_dict()
        _TaskSampler(self.dataset("copy.jsonl", rows)).load_state_dict(state)
        for changed in [rows[::-1], [rows[0], {**rows[1], "test": rows[1]["test"] + "# changed"}],
                        [rows[0], {**rows[1], "prompt": "def other(x):\n    pass\n"}]]:
            with self.assertRaisesRegex(RuntimeError, "changed"):
                _TaskSampler(self.dataset("changed.jsonl", changed)).load_state_dict(state)
        with self.assertRaises(RuntimeError):
            _TaskSampler(self.dataset("copy.jsonl", rows)).load_state_dict(
                {**state, "dataset_identity": None})

    def test_overlap_by_id_or_prompt_and_subset_identity(self):
        train = self.dataset("train.jsonl", [record()])
        for row in [record("renamed"), {**record(), "prompt": "def inc(x):\n    pass\n"},
                    {**record(), "task_id": "HumanEval_0_inc", "prompt": "different prompt"}]:
            other = self.dataset("other.jsonl", [row])
            with self.assertRaisesRegex(ValueError, "overlap"):
                train.assert_disjoint(other)
            with self.assertRaisesRegex(ValueError, "overlap"):
                other.assert_not_in_training(train.dataset_identity())
        full = self.dataset("full.jsonl", [record(), record("HumanEval/1", "other")])
        full.subset(start=1).assert_not_in_training(full.subset(limit=1).dataset_identity())
        with self.assertRaisesRegex(ValueError, "identity"):
            train.assert_not_in_training(None)

    def test_invalid_records_rejected(self):
        for rows in [[{**record(), "test": ""}], [{**record(), "entry_point": "bad()"}],
                     [{**record(), "test": "def check(:"}], [record(), record()],
                     [{**record(), "test": "pass"}]]:
            with self.assertRaises(ValueError):
                self.dataset("invalid.jsonl", rows)

    def test_train_overlap_rejected_before_selector(self):
        from ExperimentDy import train_humaneval_vgae as module
        data = self.dataset("train.jsonl", [record()])
        with patch("sys.argv", ["train", "--selection-model-dir", "unused",
                                "--dataset-path", str(data.path),
                                "--eval-dataset-path", str(data.path)]), patch.object(
            module, "MMLUAgentSelector", side_effect=AssertionError("Selector loaded")
        ):
            with self.assertRaisesRegex(ValueError, "overlap"):
                asyncio.run(module.main())

    def test_training_defaults_and_local_dataset_validity(self):
        from ExperimentDy.train_humaneval_vgae import parse_args
        from ExperimentDy.humaneval_dataset import DEFAULT_EVAL_PATH
        with patch("sys.argv", ["train", "--selection-model-dir", "unused", "--dataset-path", "unused"]):
            args = parse_args()
        self.assertEqual(args.graph_samples, 2)
        self.assertEqual(args.memory_scope, "none")
        dataset = HumanEvalExperimentDataset(DEFAULT_EVAL_PATH)
        self.assertEqual(len(dataset), 161)
        self.assertEqual(len(dataset.dataset_identity()["task_ids"]), 161)


class HumanEvalGraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_graph_initialization_execution_and_scoring(self):
        import torch
        from AgentSelection.dataset_config import build_agent_specs
        from ExperimentDy.train_humaneval_vgae import Graph, get_kwargs
        from PrePrune.llm.llm_registry import LLMRegistry

        prompt_set, specs = build_agent_specs("humaneval")
        roles = [spec.name for spec in specs]
        llm = Mock()
        llm.gen.return_value = "```python\ndef inc(x):\n    return x+1\n```"
        with patch.object(LLMRegistry, "get", return_value=llm), patch(
            "PrePrune.graph.vgae_graph.get_sentence_embedding", return_value=[0.1] * 384
        ), torch.random.fork_rng():
            kwargs = get_kwargs("FullConnected", len(roles))
            kwargs["node_kwargs"] = [{"role": role} for role in roles]
            graph = Graph(domain="humaneval", llm_name="mock", agent_names=["AnalyzeAgent"] * len(roles),
                          decision_method="FinalWriteCode", optimized_spatial=True,
                          memory_scope="none", **kwargs)
            for node in graph.nodes.values():
                self.assertEqual(node.constraint, prompt_set.get_constraint(node.role))
            raw, _, _ = await graph.node_run(
                {"task": 'def inc(x):\n    """Add one.\n    >>> inc(1)\n    2\n    """\n'},
                roles, num_rounds=1, agent_scores=[0.7] * len(roles), update_memory=False,
                fixed_edge_roles=[("Programming Expert", "Bug Fixer")],
            )
            self.assertEqual(graph.last_execution_failures, [])
            dataset = HumanEvalExperimentDataset.__new__(HumanEvalExperimentDataset)
            dataset.evaluation_timeout = 2
            self.assertTrue(dataset.evaluate_answer(raw, record())[2])
            self.assertTrue(torch.isfinite(graph.last_prob_matrix).all())


if __name__ == "__main__":
    unittest.main()
