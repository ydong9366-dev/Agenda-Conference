import unittest

from Ablation.run_mmlupro_scheduling import settings_diff


class SchedulingConfigTests(unittest.TestCase):
    def test_serial_allows_lower_concurrency(self):
        self.assertEqual(settings_diff({"llm_concurrency": 4},
                                       {"llm_concurrency": 1}, "serial"), {})

    def test_parallel_requires_same_concurrency(self):
        for mode in ("layered", "dependency"):
            self.assertIn("llm_concurrency", settings_diff(
                {"llm_concurrency": 4}, {"llm_concurrency": 1}, mode))

    def test_threshold_mismatch_is_explained(self):
        self.assertEqual(settings_diff({"density_threshold": .46},
                                       {"density_threshold": .47}, "serial"),
                         {"density_threshold": (.46, .47)})

    def test_explicit_default_capability_matches_automatic(self):
        self.assertEqual(settings_diff(
            {"capability_model": "models/agent_selection/capability_mmlupro.pkl"},
            {"capability_model": None}, "dependency"), {})


if __name__ == "__main__":
    unittest.main()
