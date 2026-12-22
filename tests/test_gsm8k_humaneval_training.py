import ast
import asyncio
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from ExperimentDy.gsm8k_dataset import GSM8KExperimentDataset
from ExperimentDy.humaneval_dataset import HumanEvalExperimentDataset


class DatasetScoringTests(unittest.TestCase):
    def test_gsm8k_final_answer_markers_and_scientific_notation(self):
        cases = [
            ("The answer is 42. Verification: 6 * 7 = 42, using 2 steps.", "42"),
            ("The answer is 1.2e3", "1200"),
            ("FINAL_ANSWER: -2.5e-2", "-0.025"),
            ("#### 42\nChecked in 2 steps.", "42"),
            (r"Therefore \boxed{1,200}. Checked twice in 2 steps.", "1200"),
            ("The answer is **$1,200**.", "1200"),
            ("The answer is 10. Correction: The answer is 12.", "12"),
            ("We tried 2 steps but cannot determine the answer.", ""),
            ("The answer is unknown after 2 steps.", ""),
            ("The answer is 1/2", ""),
            ("The answer is 1.2e", ""),
            ("Reasoning\n42", "42"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(GSM8KExperimentDataset.postprocess_answer(raw), expected)

    def test_gsm8k_numbers(self):
        for raw, expected in [(None, ""), ("", ""), ("no answer", ""),
                              ("The answer is -12", "-12"), ("1,200", "1200"),
                              ("The answer is 2.50", "2.5"), ("0", "0"),
                              (["", ["42"]], "42")]:
            with self.subTest(raw=raw):
                self.assertEqual(GSM8KExperimentDataset.postprocess_answer(raw), expected)

    def test_gsm8k_target_normalization(self):
        self.assertEqual(GSM8KExperimentDataset.record_to_target_answer(
            {"answer": "reasoning\n#### 2.00"}), "2")

    def test_humaneval_official_checks_execute(self):
        dataset = HumanEvalExperimentDataset.__new__(HumanEvalExperimentDataset)
        dataset.evaluation_timeout = 5
        record = {"task_id": "HumanEval/0", "prompt": "def inc(x):\n",
                  "entry_point": "inc", "test": "def check(candidate):\n    assert candidate(1) == 2\n"}
        for code, expected in [("def inc(x):\n    return x + 1", True),
                               ("def inc(x):\n    return 0", False)]:
            self.assertEqual(dataset.evaluate_answer(code, record)[2], expected)

    def test_humaneval_converted_checks_are_not_repeated(self):
        dataset = HumanEvalExperimentDataset.__new__(HumanEvalExperimentDataset)
        dataset.evaluation_timeout = 5
        record = {"name": "local", "prompt": "def inc(x):\n", "entry_point": "inc",
                  "test": "calls = 0\ndef check(candidate):\n    global calls\n    calls += 1\n    assert calls == 1\n    assert candidate(1) == 2\ndef test_check():\n    check(inc)\ntest_check()"}
        self.assertTrue(dataset.evaluate_answer("def inc(x):\n    return x + 1", record)[2])


class GSM8KGraphIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_agents_initialize_and_communicate_without_api_calls(self):
        import torch
        from AgentSelection.dataset_config import build_agent_specs
        from ExperimentDy.train_gsm8k_vgae import Graph, get_kwargs
        from PrePrune.llm.llm_registry import LLMRegistry

        prompt_set, specs = build_agent_specs("gsm8k")
        roles = [spec.name for spec in specs]
        task = "What is 6 times 7?"
        llm = Mock()
        llm.gen.return_value = "The answer is 42"
        llm.agen = AsyncMock(return_value="The answer is 42")
        with patch.object(LLMRegistry, "get", return_value=llm), patch(
            "PrePrune.graph.vgae_graph.get_sentence_embedding", return_value=[0.1] * 384
        ), torch.random.fork_rng():
            for training in (True, False):
                with self.subTest(training=training):
                    kwargs = get_kwargs("FullConnected", len(roles))
                    kwargs["node_kwargs"] = [{"role": role} for role in roles]
                    graph = Graph(
                        domain="gsm8k", llm_name="mock", agent_names=["AnalyzeAgent"] * len(roles),
                        decision_method="FinalRefer", optimized_spatial=True,
                        memory_scope="none", **kwargs,
                    )
                    graph.vgae.train(training)
                    self.assertEqual(len(graph.nodes), 4)
                    for node in graph.nodes.values():
                        self.assertEqual(node.constraint, prompt_set.get_constraint(node.role))
                    raw, _, _ = await graph.node_run(
                        {"task": task}, roles, num_rounds=1,
                        agent_scores=[0.7] * len(roles), update_memory=False,
                        fixed_edge_roles=[("Mathematical Analyst", "Math Solver")],
                    )
                    self.assertEqual(graph.last_execution_failures, [])
                    self.assertEqual(GSM8KExperimentDataset.postprocess_answer(raw), "42")
                    solver = next(node for node in graph.nodes.values() if node.role == "Math Solver")
                    self.assertIn("Mathematical Analyst", solver.last_prompt["user"])
                    self.assertIn("The answer is 42", solver.last_prompt["user"])
                    self.assertIn(task, graph.decision_node.last_prompt["user"])
                    self.assertTrue(torch.isfinite(graph.last_prob_matrix).all())
                    self.assertEqual(graph.node_memory_feature_dim, 0)


class TrainingEntrypointTests(unittest.TestCase):
    def test_humaneval_eval_mapping_arguments_are_forwarded(self):
        from ExperimentDy import run_humaneval_agent_selection as module
        with patch("sys.argv", ["eval", "--selection-model-dir", "unused",
                                "--optimized-spatial", "--edge-score-range", "0.490", "0.509"]):
            args = module.parse_args()
        self.assertEqual(args.edge_score_range, [0.490, 0.509])
        self.assertEqual(args.density_threshold, 0.5)
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        calls = {n.func.id: n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id in ("evaluate", "Graph")}
        kwargs = {kw.arg: ast.unparse(kw.value) for kw in calls["evaluate"].keywords}
        for name in ("edge_score_range", "density_threshold"):
            self.assertEqual(kwargs[name], f"args.{name}")
            self.assertNotIn(name, [kw.arg for kw in calls["Graph"].keywords])

    def test_gsm8k_eval_mapping_arguments_are_forwarded(self):
        from ExperimentDy import run_gsm8k_agent_selection as module
        base = ["eval", "--selection-model-dir", "unused"]
        with patch("sys.argv", base):
            args = module.parse_args()
        self.assertIsNone(args.edge_score_range)
        self.assertEqual(args.density_threshold, 0.5)
        with patch("sys.argv", base + ["--optimized-spatial", "--edge-score-range", "0.058", "0.066"]):
            self.assertEqual(module.parse_args().edge_score_range, [0.058, 0.066])
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == "evaluate")
        kwargs = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
        for name in ("edge_score_range", "density_threshold"):
            self.assertEqual(kwargs[name], f"args.{name}")

    def test_gsm8k_invalid_mapping_fails_before_model_loading(self):
        from ExperimentDy import run_gsm8k_agent_selection as module
        cases = [["--edge-score-range", "0.058", "0.066"],
                 ["--optimized-spatial", "--edge-score-range", "0.066", "0.058"],
                 ["--optimized-spatial", "--edge-score-range", "0.06", "0.06"],
                 ["--density-threshold", "1.1"]]
        for flags in cases:
            with self.subTest(flags=flags), patch("sys.argv", [
                "eval", "--selection-model-dir", "unused", *flags
            ]), patch.object(module, "MMLUAgentSelector", side_effect=AssertionError("Model loaded")):
                with self.assertRaises(ValueError):
                    asyncio.run(module.main())

    def test_gsm8k_defaults_use_graph_policy_without_memory(self):
        from ExperimentDy.train_gsm8k_vgae import parse_args
        with patch("sys.argv", ["train", "--selection-model-dir", "unused",
                                "--dataset-path", "train.jsonl"]):
            args = parse_args()
        self.assertEqual(args.graph_samples, 2)
        self.assertEqual(args.memory_scope, "none")

    def test_cli_and_forwarding(self):
        names = ["graph_samples", "training_edge_epsilon", "training_edge_epsilon_final",
                 "kl_loss_weight", "sparsity_loss_weight", "edge_cost_weight",
                 "llm_temperature", "reward_baseline_decay"]
        for domain in ["gsm8k", "humaneval"]:
            module = importlib.import_module(f"ExperimentDy.train_{domain}_vgae")
            with patch("sys.argv", ["train", "--selection-model-dir", "unused",
                                    "--dataset-path", "train.jsonl", "--graph-samples", "2"]):
                args = module.parse_args()
            self.assertEqual(args.graph_samples, 2)
            self.assertEqual(args.num_rounds, 1)
            self.assertEqual(args.sparsity_loss_weight, 0)
            self.assertEqual(args.edge_cost_weight, .01)
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Name) and n.func.id == "train_vgae")
            kwargs = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
            for name in names:
                self.assertEqual(kwargs[name], f"args.{name}")

    def test_training_requires_explicit_dataset(self):
        for domain in ["gsm8k", "humaneval"]:
            module = importlib.import_module(f"ExperimentDy.train_{domain}_vgae")
            with patch("sys.argv", ["train", "--selection-model-dir", "unused"]):
                with self.assertRaises(SystemExit):
                    module.parse_args()

    def test_invalid_training_settings_fail_before_model_loading(self):
        cases = [["--train-limit", "0"], ["--graph-samples", "0"],
                 ["--graph-samples", "2", "--num-rounds", "2"],
                 ["--graph-samples", "2", "--optimized-temporal"],
                 ["--training-edge-epsilon", "0", "--training-edge-epsilon-final", "0.1"],
                 ["--kl-loss-weight", "-1"], ["--llm-temperature", "3"]]
        for domain in ["gsm8k", "humaneval"]:
            module = importlib.import_module(f"ExperimentDy.train_{domain}_vgae")
            for flags in cases:
                with self.subTest(domain=domain, flags=flags), patch("sys.argv", [
                    "train", "--selection-model-dir", "unused", "--dataset-path", "unused", *flags
                ]), patch.object(module, "MMLUAgentSelector", side_effect=AssertionError("Model loaded")):
                    with self.assertRaises(ValueError):
                        asyncio.run(module.main())


class GSM8KDataIsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def dataset(self, name, rows):
        path = Path(self.tmp.name) / name
        path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        return GSM8KExperimentDataset(path)

    def test_resume_rejects_changed_content_and_order_but_allows_copy(self):
        from ExperimentDy.train_mmlu_vgae import _TaskSampler
        rows = [{"question": "First question", "answer": "#### 1"},
                {"question": "Second question", "answer": "#### 2"}]
        state = _TaskSampler(self.dataset("train.jsonl", rows)).state_dict()
        _TaskSampler(self.dataset("copy.jsonl", rows)).load_state_dict(state)
        for changed in [rows[::-1], [rows[0], {**rows[1], "answer": "#### 3"}],
                        [rows[0], {**rows[1], "question": "Other question"}]]:
            with self.assertRaisesRegex(RuntimeError, "changed"):
                _TaskSampler(self.dataset("changed.jsonl", changed)).load_state_dict(state)
        with self.assertRaises(RuntimeError):
            _TaskSampler(self.dataset("copy.jsonl", rows)).load_state_dict(
                {**state, "dataset_identity": None})

    def test_overlap_uses_question_not_answer_and_normalizes_whitespace(self):
        train = self.dataset("train.jsonl", [{"question": "How many?", "answer": "#### 1"}])
        test = self.dataset("test.jsonl", [{"question": "  How  many?\n", "answer": "#### 9"}])
        with self.assertRaisesRegex(ValueError, "overlap"):
            train.assert_disjoint(test)
        other = self.dataset("other.jsonl", [{"question": "Other?", "answer": "#### 1"}])
        train.assert_disjoint(other)
        with self.assertRaisesRegex(ValueError, "overlap"):
            test.assert_not_in_training(train.dataset_identity())
        other.assert_not_in_training(train.dataset_identity())
        with self.assertRaisesRegex(ValueError, "identity"):
            test.assert_not_in_training(None)

    def test_subset_identity_tracks_only_selected_records(self):
        rows = [{"question": "First?", "answer": "#### 1"},
                {"question": "Second?", "answer": "#### 2"}]
        full = self.dataset("train.jsonl", rows)
        subset = full.subset(limit=1)
        self.assertNotEqual(full.dataset_identity(), subset.dataset_identity())
        self.dataset("test.jsonl", rows[1:]).assert_not_in_training(subset.dataset_identity())

    def test_invalid_and_duplicate_records_are_rejected(self):
        for rows in [[{"question": "Q", "answer": "unknown"}],
                     [{"question": "", "answer": "#### 1"}],
                     [{"question": "Q", "answer": "#### 1"}] * 2]:
            with self.assertRaises(ValueError):
                self.dataset("invalid.jsonl", rows)

    def test_training_overlap_fails_before_loading_selector(self):
        from ExperimentDy import train_gsm8k_vgae as module
        data = self.dataset("test.jsonl", [{"question": "Q", "answer": "#### 1"}])
        with patch("sys.argv", ["train", "--selection-model-dir", "unused",
                                "--dataset-path", str(data.path),
                                "--eval-dataset-path", str(data.path)]), \
                patch.object(module, "MMLUAgentSelector", side_effect=AssertionError("Model loaded")):
            with self.assertRaisesRegex(ValueError, "overlap"):
                asyncio.run(module.main())

    def test_decision_example_is_not_a_local_evaluation_question(self):
        from PrePrune.prompt.gsm8k_prompt_set import GSM8KPromptSet
        root = Path(__file__).resolve().parents[1]
        data = GSM8KExperimentDataset(root / "datasets/gsm8k/gsm8k.jsonl")
        example = " ".join(GSM8KPromptSet.get_decision_few_shot().split())
        self.assertNotIn("Josh decides to try flipping a house", example)
        for record in data:
            self.assertNotIn(" ".join(record["question"].split()), example)


if __name__ == "__main__":
    unittest.main()
