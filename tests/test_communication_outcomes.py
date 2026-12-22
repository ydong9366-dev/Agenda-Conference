import unittest

from ExperimentDy.audit_communication_outcomes import repeat_status, summarize


class CommunicationOutcomesTests(unittest.TestCase):
    def test_single_measurement_is_not_called_repeatable(self):
        self.assertEqual(repeat_status([1]), "single_observation")
        self.assertEqual(repeat_status([1, 1]), "consistent_observations")
        self.assertEqual(repeat_status([1, 1, 0]), "mixed_observations")

    def test_receiver_gain_is_not_final_gain(self):
        row = {"question_id": "1", "receiver_delta": 1, "final_delta": 0,
               "receiver_add": "A", "receiver_retry": "B", "final_add": "A", "final_retry": "A",
               "add_cost": 2, "retry_cost": 1, "add_tokens": 20, "retry_tokens": 10}
        result = summarize([row, row])
        self.assertEqual(result["paired_observations"], 2)
        self.assertEqual(result["tasks"], 1)
        self.assertEqual(result["final_delta_counts"], {"0": 2})
        self.assertEqual(result["receiver_improved_final_unchanged"], 2)
        self.assertEqual(result["recorded_add_tokens"], 40)

    def test_changed_wrong_answer_is_zero_gain(self):
        row = {"question_id": "1", "receiver_delta": 0, "final_delta": 0,
               "receiver_add": "B", "receiver_retry": "C", "final_add": "B", "final_retry": "C",
               "add_cost": 0, "retry_cost": 0, "add_tokens": 1, "retry_tokens": 1}
        result = summarize([row])
        self.assertEqual(result["receiver_answer_changed"], 1)
        self.assertEqual(result["receiver_delta_counts"], {"0": 1})
        self.assertEqual(summarize([])["tasks"], 0)


if __name__ == "__main__":
    unittest.main()
