import unittest

from ExperimentDy.audit_communication_disagreement import disagreement_edges


class DisagreementTests(unittest.TestCase):
    def test_both_directions_without_same_answer_edges(self):
        self.assertEqual(set(disagreement_edges({'A': 'C', 'B': 'C', 'C': 'D'})),
                         {('A', 'C'), ('C', 'A'), ('B', 'C'), ('C', 'B')})

    def test_consensus_and_singleton(self):
        self.assertEqual(disagreement_edges({'A': 'C', 'B': 'C'}), [])
        self.assertEqual(disagreement_edges({'A': 'C'}), [])

    def test_invalid_not_treated_as_disagreement(self):
        with self.assertRaises(ValueError):
            disagreement_edges({'A': '', 'B': 'C'})


if __name__ == '__main__':
    unittest.main()
