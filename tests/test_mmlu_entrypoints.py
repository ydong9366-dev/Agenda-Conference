import ast
import asyncio
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets.mmlu_dataset import MMLUDataset


class MMLUAnswerTests(unittest.TestCase):
    def setUp(self):
        self.dataset = MMLUDataset.__new__(MMLUDataset)

    def test_valid_answers(self):
        for text, expected in [("A", "A"), ("b", "B"), ("(C).", "C"),
                               ("Answer: D", "D"), ("Option B", "B"),
                               ("Reasoning.\nFINAL_ANSWER: C", "C"),
                               (["", ["A"]], "A")]:
            with self.subTest(text=text):
                self.assertEqual(self.dataset.postprocess_answer(text), expected)

    def test_invalid_answers_never_guess(self):
        for text in [None, "", [], "because", "I cannot determine this", "A or B",
                     "Answer: E", "Option A\nOption B", "A description without an answer"]:
            with self.subTest(text=text), patch("random.choice", side_effect=AssertionError("Random guess")):
                self.assertEqual(self.dataset.postprocess_answer(text), "")


class MMLUEntrypointTests(unittest.TestCase):
    def test_eval_mapping_cli_and_forwarding(self):
        from ExperimentDy.run_mmlu_agent_selection import parse_args
        base = ["eval", "--selection-model-dir", "unused"]
        with patch("sys.argv", base):
            self.assertIsNone(parse_args().edge_score_range)
        with patch("sys.argv", base + ["--edge-score-range", "0.37", "0.45"]):
            self.assertEqual(parse_args().edge_score_range, [.37, .45])
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / "ExperimentDy/run_mmlu_agent_selection.py").read_text(encoding="utf-8"))
        call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name) and n.func.id == "evaluate")
        self.assertEqual({kw.arg: ast.unparse(kw.value) for kw in call.keywords}
                         ["edge_score_range"], "args.edge_score_range")

    def test_invalid_eval_mapping_fails_before_loading_models(self):
        from ExperimentDy.run_mmlu_agent_selection import main
        for flags in [["--edge-score-range", ".37", ".45"],
                      ["--optimized-spatial", "--edge-score-range", ".45", ".37"]]:
            with patch("sys.argv", ["eval", "--selection-model-dir", "unused", *flags]):
                with self.assertRaises(ValueError):
                    asyncio.run(main())

    def test_graph_samples_cli_and_defaults(self):
        from ExperimentDy.train_mmlu_vgae import parse_args
        with patch("sys.argv", ["train", "--selection-model-dir", "unused", "--graph-samples", "2"]):
            args = parse_args()
        self.assertEqual(args.graph_samples, 2)
        self.assertEqual(args.sparsity_loss_weight, 0)
        self.assertEqual(args.edge_cost_weight, .01)
        self.assertEqual(args.save_model, "models/vgae/mmlu/model.pth")

    def test_training_passes_graph_samples(self):
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / "ExperimentDy/train_mmlu_vgae.py").read_text(encoding="utf-8"))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "train_vgae"]
        self.assertEqual(len(calls), 1)
        kwargs = {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords}
        self.assertEqual(kwargs["graph_samples"], "args.graph_samples")

    def test_evaluation_has_no_training_call_or_dev_data(self):
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / "ExperimentDy/run_mmlu_agent_selection.py").read_text(encoding="utf-8"))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
        self.assertFalse(any(node.func.id in {"train", "train_vgae"} for node in calls))
        dataset_calls = [node for node in calls if node.func.id == "MMLUDataset"]
        self.assertEqual(len(dataset_calls), 1)
        self.assertEqual(ast.unparse(dataset_calls[0].args[0]), "args.split")


if __name__ == "__main__":
    unittest.main()
