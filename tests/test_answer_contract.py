import unittest

from PrePrune.utils.answer_contract import parse_final_answer


class AnswerContractTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_final_answer("Brief reasoning.\nFINAL_ANSWER: D"), "D")

    def test_invalid(self):
        for text in ("A\nReasoning\nFINAL_ANSWER: D", "FINAL_ANSWER: A\nFINAL_ANSWER: D",
                     "Reasoning\nFINAL_ANSWER: D\nACCEPT", "Reasoning\nFINAL_ANSWER: K",
                     "D", "Reasoning FINAL_ANSWER: D"):
            with self.subTest(text=text):
                self.assertEqual(parse_final_answer(text), "")


if __name__ == "__main__":
    unittest.main()
