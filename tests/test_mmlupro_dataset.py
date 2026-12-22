import unittest

import pandas as pd

from AgentSelection.data_loader import _parse_options as parse_selection_options
from datasets.mmlupro_dataset import MMLUProDataset
from PrePrune.prompt.mmlupro_prompt_set import MMLUProPromptSet


class MMLUProDatasetTests(unittest.TestCase):
    def test_parses_numpy_style_options_without_commas(self):
        raw = "['first option' 'second, with comma' 'third option']"

        self.assertEqual(
            MMLUProDataset._parse_options(raw),
            ["first option", "second, with comma", "third option"],
        )

    def test_preserves_latex_escapes_and_decodes_quoted_characters(self):
        raw = r"['C=2\\pi' '\texttheta/2' 'it\'s valid' '\x08ullet']"

        self.assertEqual(
            MMLUProDataset._parse_options(raw),
            [r"C=2\pi", r"\texttheta/2", "it's valid", r"\x08ullet"],
        )

    def test_agent_selection_uses_same_mmlupro_option_parser(self):
        raw = r"['C=2\\pi' '\texttheta/2' '\x08ullet']"

        parsed = parse_selection_options(
            {"options": raw},
            dataset="mmlu-pro",
        )

        self.assertEqual(list(parsed.values()), MMLUProDataset._parse_options(raw))

    def test_record_to_input_emits_each_option_label(self):
        record = pd.Series(
            {
                "question_id": 1,
                "question": "Choose one.",
                "options": "['alpha' 'beta' 'gamma']",
            }
        )

        task = MMLUProDataset.record_to_input(record)["task"]

        self.assertIn("Option A: alpha", task)
        self.assertIn("Option B: beta", task)
        self.assertIn("Option C: gamma", task)

    def test_answer_parsing_is_strict_and_deterministic(self):
        dataset = MMLUProDataset.__new__(MMLUProDataset)

        self.assertEqual(dataset.postprocess_answer("J"), "J")
        self.assertEqual(dataset.postprocess_answer("Final answer: H"), "H")
        self.assertEqual(dataset.postprocess_answer("Reasoning. Answer is F."), "F")
        self.assertEqual(dataset.postprocess_answer("The answer is incorrect."), "")
        self.assertEqual(dataset.postprocess_answer("The reasoning is inconclusive."), "")
        self.assertEqual(dataset.postprocess_answer(None), "")
        self.assertEqual(dataset.postprocess_answer("Reasoning.\nFINAL_ANSWER: D"), "D")
        self.assertEqual(dataset.postprocess_answer("A\nReasoning.\nFINAL_ANSWER: D"), "")
        self.assertEqual(dataset.postprocess_answer("FINAL_ANSWER: A\nFINAL_ANSWER: D"), "")

    def test_prompt_answer_parser_matches_dataset_parser(self):
        prompt_set = MMLUProPromptSet()

        self.assertEqual(prompt_set.postprocess_answer("Option G"), "G")
        self.assertEqual(prompt_set.postprocess_answer("No valid choice"), "")

    def test_agent_constraint_includes_role_and_answer_instructions(self):
        constraint = MMLUProPromptSet.get_analyze_constraint("Mathematician")

        self.assertIn("You are a mathematician", constraint)
        self.assertIn("FINAL_ANSWER: X", constraint)
        self.assertIn("Analyze the question first", constraint)


if __name__ == "__main__":
    unittest.main()
