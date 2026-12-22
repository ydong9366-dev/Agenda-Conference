import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from ExperimentDy.graph_policy_training import (
    GRAPH_POLICY_OBJECTIVE, graph_policy_loss, leave_one_out_advantages,
    run_graph_policy_batch,
)
from ExperimentDy.train_mmlu_vgae import (
    _evaluate_dataset_answer, _save_checkpoint, _TaskSampler, train_vgae,
)
from PrePrune.gnn.vgae import VGAE
from PrePrune.graph.vgae_graph import Graph


class GraphPolicyMathTests(unittest.TestCase):
    def test_leave_one_out_and_reward_shift(self):
        rewards = torch.tensor([1.0, 0.0, 0.5], requires_grad=True)
        expected = torch.tensor([0.75, -0.75, 0.0])
        self.assertTrue(torch.allclose(leave_one_out_advantages(rewards), expected))
        self.assertFalse(leave_one_out_advantages(rewards).requires_grad)
        self.assertTrue(torch.allclose(leave_one_out_advantages(rewards + 5), expected))
        with self.assertRaises(ValueError):
            leave_one_out_advantages([1.0])

    def test_gradient_favors_rewarded_graph_and_ties_have_zero_gradient(self):
        for rewards, expected_sign in [([1., 0.], -1), ([0., 1.], 1), ([1., 1.], 0)]:
            logit = torch.tensor(0., requires_grad=True)
            p = logit.sigmoid()
            loss, _ = graph_policy_loss([p.log(), (1 - p).log()], rewards)
            loss.backward()
            self.assertEqual(torch.sign(logit.grad).item(), expected_sign)

    def test_policy_gradient_reaches_encoder_variance_and_decoder(self):
        torch.manual_seed(42)
        model = VGAE(4, 8, 2)
        model.train()
        x = torch.randn(3, 4)
        edges = torch.tensor([[0, 1], [1, 2]])
        logs = []
        for selected in [True, False]:
            z, _, _ = model.encode(x, edges)
            p = model.decode(z)[0, 1]
            logs.append(p.log() if selected else (1 - p).log())
        loss, _ = graph_policy_loss(logs, [1., 0.])
        loss.backward()
        for module in (model.encoder.mu_proj, model.encoder.logstd_proj, model.decoder[2]):
            self.assertTrue(torch.isfinite(module.weight.grad).all())
            self.assertGreater(module.weight.grad.abs().sum().item(), 0)

    def test_runtime_likelihood_includes_rejections_and_excludes_cycle_mask(self):
        graph = Graph.__new__(Graph)
        graph.nodes = {role: _Node(role) for role in ["A", "B"]}
        graph.optimized_spatial = True
        graph.potential_spatial_edges = [("A", "B"), ("B", "A")]
        graph.spatial_masks = [1., 1.]
        graph.spatial_logits = torch.logit(torch.tensor([.5, .25], requires_grad=True))
        with patch("torch.rand", side_effect=[torch.tensor([.9]), torch.tensor([.9])]) as rng:
            log_prob, _ = graph.construct_spatial_connection(
                agent_res_name=["A", "B"], sampling_epsilon=.2,
            )
        self.assertAlmostEqual(log_prob.item(), torch.tensor(.4 * .6).log().item(), places=6)
        self.assertEqual(rng.call_count, 2)
        with patch("torch.rand", return_value=torch.tensor([.1])) as rng:
            log_prob, _ = graph.construct_spatial_connection(
                agent_res_name=["A", "B"], sampling_epsilon=.2,
            )
        self.assertAlmostEqual(log_prob.item(), torch.tensor(.6).log().item(), places=6)
        self.assertEqual(rng.call_count, 1)


class _Node:
    def __init__(self, role):
        self.role = self.id = role
        self.memory = 7
        self.outputs = []
        self.last_prompt = {}
        self.cmemory_bank = {}
        self.spatial_successors = []

    def update_memorybank(self, *args, **kwargs):
        self.memory = self.outputs[0]

    def add_successor(self, other, connection_type):
        self.spatial_successors.append(other)


class _Graph:
    events = []
    outcomes = []
    memory_scope = "session"
    memory_layout = "global"
    detect_state_race = memory_race_probe = optimized_temporal = False
    llm_name = "mock"
    node_format_json = {}

    def __init__(self):
        self.vgae = torch.nn.Linear(1, 1)
        self.nodes = {role: _Node(role) for role in ["A", "B"]}
        self.potential_spatial_edges = [("A", "B")]
        self.spatial_masks = [1.0]

    async def node_run(self, task_input, agents, num_rounds, **kwargs):
        correct, edge, failed = self.outcomes[len(self.events)]
        self.events.append((self.export_memory_state(), id(self.vgae), kwargs))
        for node in self.nodes.values():
            node.output = int(correct)
            node.outputs = [int(correct)]
        if edge:
            self.nodes["A"].spatial_successors = [self.nodes["B"]]
        p = self.vgae.weight[0, 0].sigmoid()
        self.last_mean_prob_matrix = p.expand(2, 2)
        self.kl_loss = self.vgae.weight.square().mean()
        self.last_execution_failures = ["A"] if failed else []
        return ["A" if correct else "B"], (p.log() if edge else (1 - p).log()), [[0, .5], [0, 0]]

    def export_memory_state(self):
        return {role: node.memory for role, node in self.nodes.items()}

    def import_memory_state(self, state):
        for role, value in state.items():
            self.nodes[role].memory = value


class _Dataset:
    def __len__(self):
        return 1

    def __getitem__(self, index):
        return {"task": "question"}

    record_to_input = staticmethod(lambda record: record)
    record_to_target_answer = staticmethod(lambda record: "A")
    postprocess_answer = staticmethod(lambda raw: raw[0])


class GraphPolicyExecutionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        _Graph.events = []
        _Graph.outcomes = [(False, False, False), (True, True, False)]
        self.graph = _Graph()

    async def run_batch(self, roles=None, **overrides):
        async def selector(tasks, domain):
            return {tasks[0]: roles or ["A", "B"]}, {tasks[0]: [.8, .7]}, []
        kwargs = dict(
            graph_samples=2, evaluate_answer=_evaluate_dataset_answer, num_rounds=1,
            training_edge_epsilon=.1, sparsity_loss_weight=0., edge_cost_weight=0.,
            kl_loss_weight=0., iteration=1, llm_temperature=0., domain="mmlupro",
        )
        kwargs.update(overrides)
        with patch("ExperimentDy.graph_policy_training.log_topology_trace") as trace:
            result = await run_graph_policy_batch(
                self.graph, _Dataset(), selector, [{"task": "question"}], **kwargs,
            )
        return result, trace

    async def test_shared_pre_task_memory_and_model_and_first_sample_commit(self):
        result, trace = await self.run_batch()
        self.assertEqual(len(_Graph.events), 2)
        for memory, model_id, kwargs in _Graph.events:
            self.assertEqual(memory, {"A": 7, "B": 7})
            self.assertEqual(model_id, id(self.graph.vgae))
            self.assertFalse(kwargs["update_memory"])
            self.assertIsNone(kwargs["threshold"])
        self.assertEqual(self.graph.export_memory_state(), {"A": 0, "B": 0})
        self.assertEqual(result["graph_policy"]["accuracy_contrast_groups"], 1)
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(trace.call_count, 2)
        result["loss"].backward()
        self.assertLess(self.graph.vgae.weight.grad.item(), 0)

    async def test_failure_invalidates_whole_group_and_memory(self):
        _Graph.outcomes[1] = (False, True, True)
        result, trace = await self.run_batch()
        self.assertIsNone(result["loss"])
        self.assertEqual(result["invalid_tasks"], 1)
        self.assertEqual(result["reward_count"], 0)
        self.assertEqual(self.graph.export_memory_state(), {"A": 7, "B": 7})
        self.assertFalse(trace.call_args.kwargs["extra"]["valid_group"])

    async def test_all_tasks_use_batch_start_memory(self):
        _Graph.outcomes = [(False, False, False), (True, True, False)] * 2

        async def selector(tasks, domain):
            return {t: ["A", "B"] for t in tasks}, {t: [.8, .7] for t in tasks}, []

        with patch("ExperimentDy.graph_policy_training.log_topology_trace"):
            await run_graph_policy_batch(
                self.graph, _Dataset(), selector,
                [{"task": "first"}, {"task": "second"}], graph_samples=2,
                evaluate_answer=_evaluate_dataset_answer, num_rounds=1,
                training_edge_epsilon=0., sparsity_loss_weight=0., edge_cost_weight=0.,
                kl_loss_weight=0., iteration=1, llm_temperature=0., domain="mmlupro",
            )
        self.assertEqual(len(_Graph.events), 4)
        self.assertTrue(all(memory == {"A": 7, "B": 7}
                            for memory, _, _ in _Graph.events))

    async def test_first_failure_stops_group_without_extra_calls(self):
        _Graph.outcomes[0] = (False, False, True)
        result, _ = await self.run_batch()
        self.assertEqual(result["graph_policy"]["rollouts"], 1)
        self.assertIsNone(result["loss"])

    async def test_single_agent_only_executes_once_without_topology_loss(self):
        result, _ = await self.run_batch(roles=["A"])
        self.assertEqual(result["graph_policy"]["rollouts"], 1)
        self.assertEqual(result["processed_tasks"], 1)
        self.assertIsNone(result["loss"])
        self.assertEqual(self.graph.nodes["B"].memory, 7)

    async def test_identical_graphs_are_not_resampled(self):
        _Graph.outcomes = [(True, False, False)] * 2
        result, _ = await self.run_batch()
        self.assertEqual(len(_Graph.events), 2)
        self.assertEqual(result["graph_policy"]["mean_distinct_graphs"], 1)
        self.assertEqual(result["graph_policy"]["tie_groups"], 1)
        result["loss"].backward()
        self.assertEqual(self.graph.vgae.weight.grad.item(), 0)

    async def test_equal_accuracy_can_still_have_cost_advantage(self):
        _Graph.outcomes = [(True, False, False), (True, True, False)]
        result, _ = await self.run_batch(edge_cost_weight=.01)
        self.assertEqual(result["graph_policy"]["accuracy_contrast_groups"], 0)
        self.assertEqual(result["graph_policy"]["tie_groups"], 0)
        result["loss"].backward()
        self.assertGreater(self.graph.vgae.weight.grad.item(), 0)

    async def test_multiround_rejected_before_calls(self):
        with self.assertRaises(ValueError):
            await self.run_batch(num_rounds=2)
        self.assertFalse(_Graph.events)

    async def test_trainer_dispatch_and_checkpoint_metadata(self):
        async def selector(tasks, domain):
            return {"question": ["A", "B"]}, {"question": [.8, .7]}, []
        kwargs = dict(
            iterations=1, batch_size=1, num_rounds=1, lr=.001, save_path=Path("unused.pth"),
            density_threshold=.5, ablation_top_k=1, communication_loss_weight=2.,
            communication_blend=.1, ablation_interval=1, graph_samples=2,
        )
        with patch("ExperimentDy.train_mmlu_vgae._run_training_batch") as legacy, patch(
            "ExperimentDy.train_mmlu_vgae._save_checkpoint"
        ) as save, patch("ExperimentDy.graph_policy_training.log_topology_trace"):
            await train_vgae(self.graph, _Dataset(), selector, **kwargs)
            legacy.assert_not_called()
            self.assertEqual(save.call_args.kwargs["graph_samples"], 2)
            self.assertEqual(save.call_args.kwargs["reward_baseline"], .5)
        for resume in [
            {"training_objective": "policy_plus_confirmed_local_add_remove_v3"},
            {"training_objective": GRAPH_POLICY_OBJECTIVE, "graph_samples": 3},
        ]:
            with self.assertRaisesRegex(ValueError, "objective or graph-samples"):
                await train_vgae(self.graph, _Dataset(), selector, resume_state=resume, **kwargs)

    def test_saved_checkpoint_records_new_objective(self):
        self.graph.domain = "mmlupro"
        self.graph.node_feature_dim = self.graph.edge_feature_dim = 1
        optimizer = torch.optim.Adam(self.graph.vgae.parameters())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            _save_checkpoint(
                self.graph, optimizer, path, iteration=1, reward_baseline=.5,
                task_sampler=_TaskSampler(_Dataset()), graph_samples=2,
            )
            payload = torch.load(path, map_location="cpu")
        self.assertEqual(payload["training_objective"], GRAPH_POLICY_OBJECTIVE)
        self.assertEqual(payload["graph_samples"], 2)


if __name__ == "__main__":
    unittest.main()
