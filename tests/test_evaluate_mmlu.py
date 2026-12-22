import unittest
import asyncio
from unittest.mock import patch

import numpy as np
import torch

from ExperimentDy.evaluate_mmlu import evaluate, _resolve_edge_threshold, _remap_edge_scores
from PrePrune.graph.vgae_graph import Graph


class _Vgae:
    def eval(self):
        return self


class _FailingGraph:
    def __init__(self):
        self.vgae = _Vgae()

    async def node_run(self, *args, **kwargs):
        raise RuntimeError("synthetic evaluation failure")


class _Dataset:
    def __iter__(self):
        return iter([{"task": "question", "answer": "A"}])

    @staticmethod
    def record_to_input(record):
        return {"task": record["task"]}

    @staticmethod
    def record_to_target_answer(record):
        return record["answer"]

    @staticmethod
    def str_task_to_input(task):
        return {"task": task}

    @staticmethod
    def postprocess_answer(answer):
        return answer[0]


async def _selector(tasks, domain):
    task = tasks[0]
    return {task: ["Agent"]}, {task: [0.8]}, ["Agent"]


class EvaluateMMLUTests(unittest.IsolatedAsyncioTestCase):
    async def test_humaneval_trace_keeps_code_and_failure_reason(self):
        from ExperimentDy.humaneval_dataset import HumanEvalExperimentDataset
        dataset = HumanEvalExperimentDataset.__new__(HumanEvalExperimentDataset)
        dataset.evaluation_timeout = 2
        dataset._records = [{"task_id": "audit", "prompt":
                             'def inc(x):\n    """Add one."""',
                             "entry_point": "inc", "test":
                             'def check(candidate):\n    assert candidate(1) == 2'}]

        class CodeGraph(_TopologyGraph):
            async def node_run(self, *args, **kwargs):
                return ['def inc(x): return 99'], 0, np.zeros((2, 2))

        with patch("ExperimentDy.evaluate_mmlu.log_topology_trace") as trace:
            score = await evaluate(CodeGraph(), dataset, _selector, domain="humaneval")
        self.assertEqual(score, 0)
        details = trace.call_args.kwargs["extra"]
        self.assertEqual(details["raw_answer"], 'def inc(x): return 99')
        self.assertEqual(details["extracted_code"], details["raw_answer"])
        self.assertIn("AssertionError", details["evaluation_error"])

    async def test_same_role_tasks_overlap_with_global_llm_limit(self):
        class Dataset(_Dataset):
            def __iter__(self):
                return iter([{"task": f"question-{index}", "answer": "A"}
                             for index in range(3)])

        tracker = {
            "active_tasks": 0,
            "max_active_tasks": 0,
            "active_llm": 0,
            "max_active_llm": 0,
        }

        class ConcurrentGraph(_TopologyGraph):
            def __deepcopy__(self, memo):
                return ConcurrentGraph()

            async def node_run(self, input_dict, agents, num_rounds, **kwargs):
                tracker["active_tasks"] += 1
                tracker["max_active_tasks"] = max(
                    tracker["max_active_tasks"], tracker["active_tasks"]
                )

                async def llm_call():
                    async with kwargs["llm_semaphore"]:
                        tracker["active_llm"] += 1
                        tracker["max_active_llm"] = max(
                            tracker["max_active_llm"], tracker["active_llm"]
                        )
                        await asyncio.sleep(.01)
                        tracker["active_llm"] -= 1

                try:
                    await asyncio.gather(llm_call(), llm_call())
                finally:
                    tracker["active_tasks"] -= 1
                return ["A"], 0, np.zeros((2, 2))

        async def selector(tasks, domain):
            return (
                {task: ["Agent"] for task in tasks},
                {task: [.8] for task in tasks},
                ["Agent"],
            )

        with patch("ExperimentDy.evaluate_mmlu.log_topology_trace"):
            score = await evaluate(
                ConcurrentGraph(), Dataset(), selector,
                eval_batch_size=3, llm_concurrency=2,
            )

        self.assertEqual(score, 1)
        self.assertEqual(tracker["max_active_tasks"], 3)
        self.assertEqual(tracker["max_active_llm"], 2)

    async def test_rejects_invalid_concurrency(self):
        with self.assertRaisesRegex(ValueError, "llm_concurrency"):
            await evaluate(
                _FailingGraph(), _Dataset(), _selector, llm_concurrency=0
            )

    async def test_progress_counts_completed_tasks_including_failures(self):
        class Dataset(_Dataset):
            def __iter__(self):
                return iter([{"task": task, "answer": "A"}
                             for task in ["slow", "wrong", "failed"]])

        class ProgressGraph(_TopologyGraph):
            async def node_run(self, input_dict, *args, **kwargs):
                task = input_dict["task"]
                if task == "slow":
                    await asyncio.sleep(.02)
                if task == "failed":
                    raise RuntimeError("synthetic failure")
                return ["B" if task == "wrong" else "A"], 0, np.zeros((2, 2))

        async def selector(tasks, domain):
            return {task: [task] for task in tasks}, {task: [.8] for task in tasks}, tasks

        with patch("builtins.print") as output, patch("ExperimentDy.evaluate_mmlu.log_topology_trace"):
            score = await evaluate(ProgressGraph(), Dataset(), selector, eval_batch_size=3)
        progress = [call for call in output.call_args_list
                    if call.args and str(call.args[0]).startswith("[Evaluation Progress]")]
        self.assertEqual(len(progress), 3)
        for index, call in enumerate(progress, 1):
            self.assertIn(f"{index}/3", call.args[0])
            self.assertTrue(call.kwargs["flush"])
        self.assertIn("Accuracy: 33.33% (1/3) FailedTasks: 1", progress[-1].args[0])
        self.assertAlmostEqual(score, 1 / 3)

    def test_score_mapping_clips_and_preserves_placeholders(self):
        raw = np.array([[0, .43, .45], [.465, 0, .48], [.49, .51, 0]])
        scores = _remap_edge_scores(raw, (.44, .49))
        np.testing.assert_allclose(scores, [[0, 0, .2], [.5, 0, .8], [1, 1, 0]])
        self.assertEqual(raw[0, 1], .43)

    def test_threshold_equivalence_and_boundaries(self):
        self.assertEqual(_resolve_edge_threshold(.5), .5)
        self.assertAlmostEqual(_resolve_edge_threshold(.5, (.44, .49)), .465)
        self.assertEqual(_resolve_edge_threshold(0, (.44, .49)), 0)
        self.assertEqual(_resolve_edge_threshold(1, (.44, .49)), .49)
        for bounds in [(.49, .44), (.44, .44), (-.1, .5), (0, 1.1), (float('nan'), .5)]:
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                _resolve_edge_threshold(.5, bounds)

    async def test_mapping_controls_real_edges_and_preserves_raw_trace(self):
        async def selector(tasks, domain):
            return {tasks[0]: ["A", "B"]}, {tasks[0]: [.8, .7]}, ["A", "B"]

        traces = []
        for bounds in [None, (.44, .49)]:
            with patch("ExperimentDy.evaluate_mmlu.log_topology_trace") as trace:
                score = await evaluate(
                    graph=_TopologyGraph(), dataset=_Dataset(), agent_selector=selector,
                    density_threshold=.5, edge_score_range=bounds,
                )
                self.assertEqual(score, 1)
                traces.append(trace.call_args.kwargs)
        self.assertEqual(traces[0]["executed_edges"], [])
        self.assertEqual(len(traces[1]["executed_edges"]), 1)
        self.assertEqual(traces[1]["executed_edges"][0]["source_role"], "A")
        self.assertAlmostEqual(traces[1]["edge_prob_matrix"][0, 1], .48, places=6)
        self.assertAlmostEqual(traces[1]["extra"]["edge_score_matrix"][0, 1], .8, delta=1e-6)
        self.assertAlmostEqual(traces[1]["extra"]["effective_raw_threshold"], .465)
        self.assertNotIn("edge_score_matrix", traces[0]["extra"])

    async def test_mapping_requires_optimized_spatial(self):
        with self.assertRaisesRegex(ValueError, "optimized spatial"):
            await evaluate(_FailingGraph(), _Dataset(), _selector, edge_score_range=(.44, .49))

    def test_mapping_retains_masks_and_dag_constraints(self):
        graph = _TopologyGraph()
        graph.spatial_masks = [0., 1.]
        graph.construct_spatial_connection(
            agent_res_name=["A", "B"], threshold=_resolve_edge_threshold(0, (.44, .49)),
        )
        self.assertEqual(graph.nodes["A"].spatial_successors, [])
        self.assertEqual(graph.nodes["B"].spatial_successors, [graph.nodes["A"]])

    def test_cli_accepts_explicit_score_range(self):
        from ExperimentDy.run_mmlupro_agent_selection import parse_args
        with patch("sys.argv", ["evaluate", "--selection-model-dir", "unused", "--optimized-spatial",
                                "--edge-score-range", "0.44", "0.49"]):
            args = parse_args()
        self.assertEqual(args.edge_score_range, [.44, .49])

    async def test_failed_task_counts_as_incorrect(self):
        score = await evaluate(
            graph=_FailingGraph(),
            dataset=_Dataset(),
            agent_selector=_selector,
            limit_questions=1,
        )

        self.assertEqual(score, 0.0)


class _EdgeNode:
    def __init__(self, role):
        self.id = self.role = role
        self.spatial_predecessors = []
        self.spatial_successors = []

    def add_successor(self, other, connection_type):
        self.spatial_successors.append(other)
        other.spatial_predecessors.append(self)


class _TopologyGraph(Graph):
    def __init__(self):
        self.vgae = _Vgae()
        self.optimized_spatial = True
        self.nodes = {role: _EdgeNode(role) for role in ["A", "B"]}
        self.potential_spatial_edges = [("A", "B"), ("B", "A")]
        self.spatial_masks = [1., 1.]
        self.spatial_logits = torch.logit(torch.tensor([.48, .47]))

    async def node_run(self, input_dict, agents, num_rounds, **kwargs):
        assert kwargs["update_memory"] is False
        log_prob, weights = self.construct_spatial_connection(
            agent_res_name=agents, threshold=kwargs["threshold"],
        )
        return ["A"], log_prob, weights


if __name__ == "__main__":
    unittest.main()
