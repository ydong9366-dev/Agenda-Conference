import contextlib
import io
import unittest
from unittest.mock import patch

from ExperimentDy.train_memoryarena_vgae import parse_args, rollout_group
from tests.test_memoryarena_training import FakeGraph, FakeEnvironment, fixture_groups


class EdgeThresholdTests(unittest.IsolatedAsyncioTestCase):
    def test_cli_default_and_override(self):
        argv = ["--evaluate", "test", "--load-model", "unused.pth", "--output", "unused.jsonl"]
        self.assertEqual(parse_args(argv).edge_threshold, .5)
        for value in ("0", "0.7", "1"):
            self.assertEqual(parse_args(argv + ["--edge-threshold", value]).edge_threshold, float(value))
        for value in ("-0.1", "1.1", "nan", "inf"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(argv + ["--edge-threshold", value])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--output", "unused.jsonl", "--edge-threshold", ".7"])

    async def test_rollout_forwards_threshold_only_in_evaluation(self):
        original = FakeGraph.node_run
        for training in (True, False):
            for ablate in (True, False):
                observed = []

                async def audited(graph, *args, **kwargs):
                    observed.append(kwargs["threshold"])
                    return await original(graph, *args, **kwargs)

                with patch.object(FakeGraph, "node_run", audited):
                    await rollout_group(
                        FakeGraph(), fixture_groups()["formal_reasoning_math:0"],
                        [(["A", "B"], [.5, .5])], FakeEnvironment(),
                        max_steps=1, epsilon=.1, temperature=0, training=training,
                        ablate_memory=ablate, edge_threshold=.7)
                self.assertEqual(observed, [None if training else .7])


if __name__ == "__main__":
    unittest.main()
