import copy
import tempfile
import unittest
from types import SimpleNamespace
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import torch

from ExperimentDy.train_mmlu_vgae import (
    _build_communication_target,
    _checkpoint_schema,
    _communication_label,
    _communication_loss,
    _load_checkpoint,
    _save_checkpoint,
    _TaskSampler,
    _run_training_batch,
)
from PrePrune.graph.vgae_graph import Graph
from PrePrune.agents.analyze_agent import AnalyzeAgent


class _MemoryNode:
    def __init__(self, role, imemory=None, cmemory=None):
        self.role = role
        self.memory_bank = copy.deepcopy(imemory or [])
        self.cmemory_bank = copy.deepcopy(cmemory or {})

    def get_memory_snapshot(self):
        return {
            "IMemory": self.memory_bank[0] if self.memory_bank else {},
            "CMemory": copy.deepcopy(self.cmemory_bank),
        }

    def _load_memory_payload(self, payload):
        imemory = payload.get("IMemory")
        self.memory_bank = [copy.deepcopy(imemory)] if imemory else []
        self.cmemory_bank = copy.deepcopy(payload.get("CMemory", {}))

    def get_cmemory_for_peer(self, role):
        return self.cmemory_bank.get(role, [])


class _Dataset:
    def __init__(self, size):
        self.items = list(range(size))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class VgaeTrainingLogicTests(unittest.TestCase):
    def test_empty_agent_response_is_marked_before_fallback_and_resets(self):
        agent = AnalyzeAgent.__new__(AnalyzeAgent)
        agent.domain = "mmlu"
        agent._process_inputs = lambda *args: ("system", "user")
        agent.llm = SimpleNamespace(gen=lambda *args, **kwargs: "")
        response = agent._execute({}, {}, {})
        self.assertTrue(response)
        self.assertTrue(agent.last_execution_failed)
        agent.llm.gen = lambda *args, **kwargs: "valid reasoning"
        agent._execute({}, {}, {})
        self.assertFalse(agent.last_execution_failed)

    def test_communication_label_covers_all_binary_outcomes(self):
        self.assertEqual(_communication_label(1.0, 0.0), 1.0)
        self.assertIsNone(_communication_label(1.0, 1.0))
        self.assertEqual(_communication_label(0.0, 1.0), 0.0)
        self.assertIsNone(_communication_label(0.0, 0.0))

    def test_communication_target_keeps_positive_and_negative_labels(self):
        candidates = [
            (0.8, 0, 1, "A", "B"),
            (0.7, 1, 0, "B", "A"),
            (0.6, 0, 2, "A", "C"),
        ]
        values = {("A", "B"): 1.0, ("B", "A"): 0.0, ("A", "C"): None}

        target, mask = _build_communication_target(
            (3, 3),
            candidates,
            values,
            device="cpu",
            dtype=torch.float32,
            blend=0.1,
        )

        self.assertAlmostEqual(target[0, 1].item(), 0.95, places=6)
        self.assertAlmostEqual(target[1, 0].item(), 0.05, places=6)
        self.assertEqual(mask.sum().item(), 2)

    def test_communication_loss_trains_sample_and_mean_in_correct_direction(self):
        mean = torch.tensor([0.5, 0.5, 0.5], requires_grad=True)
        sample = torch.tensor([0.6, 0.6, 0.6], requires_grad=True)
        loss = _communication_loss(mean, sample, torch.tensor([1., 0., 0.]),
                                   torch.tensor([True, True, False]))
        loss.backward()
        for probs in (mean, sample):
            self.assertLess(probs.grad[0], 0)
            self.assertGreater(probs.grad[1], 0)
            self.assertEqual(probs.grad[2], 0)

    def test_communication_supervision_reaches_variational_encoder_without_kl(self):
        from PrePrune.gnn.vgae import VGAE
        torch.manual_seed(42)
        model = VGAE(4, 8, 2)
        model.train()
        z, mu, _ = model.encode(torch.randn(3, 4), torch.tensor([[0, 1], [1, 2]]))
        mask = torch.tensor([[False, True, False], [False, False, True],
                             [False, False, False]])
        target = torch.zeros(3, 3)
        target[0, 1] = 1
        _communication_loss(model.decode(mu), model.decode(z), target, mask).backward()
        for module in (model.encoder.mu_proj, model.encoder.logstd_proj, model.decoder[2]):
            self.assertTrue(torch.isfinite(module.weight.grad).all())
            self.assertGreater(module.weight.grad.abs().sum().item(), 0)

    def test_memory_state_is_copied_between_graphs(self):
        source = Graph.__new__(Graph)
        source.nodes = OrderedDict(
            [("a", _MemoryNode("A", [{"fact": "source"}], {"B": [1]}))]
        )
        target = Graph.__new__(Graph)
        target.nodes = OrderedDict([("a", _MemoryNode("A"))])

        target.import_memory_state(source.export_memory_state())
        source.nodes["a"].memory_bank[0]["fact"] = "changed"

        self.assertEqual(target.nodes["a"].memory_bank[0]["fact"], "source")
        self.assertEqual(target.nodes["a"].cmemory_bank, {"B": [1]})

    def test_directed_edge_reads_receivers_memory_of_sender(self):
        graph = Graph.__new__(Graph)
        graph.edge_memory_feature_dim = 1
        graph.nodes = OrderedDict(
            [
                ("a", _MemoryNode("A", cmemory={"B": ["wrong"]})),
                ("b", _MemoryNode("B", cmemory={"A": ["correct"]})),
            ]
        )
        node_features = torch.zeros((2, 2))

        def encode_memory(memory):
            return [1.0] if memory == ["correct"] else [0.0]

        with patch(
            "PrePrune.graph.vgae_graph.memory_bank_to_feature_vector",
            side_effect=encode_memory,
        ):
            pairwise = graph.construct_pairwise_feature(node_features)

        self.assertEqual(pairwise[0, 1, -1].item(), 1.0)

    def test_checkpoint_round_trip_and_schema_validation(self):
        graph = Graph.__new__(Graph)
        graph.nodes = OrderedDict([("a", _MemoryNode("A", [{"x": 1}]))])
        graph.node_feature_dim = 4
        graph.edge_feature_dim = 9
        graph.domain = "mmlu"
        graph.memory_scope = "session"
        graph.memory_layout = "global"
        graph.vgae = torch.nn.Linear(4, 1)
        optimizer = torch.optim.Adam(graph.vgae.parameters())
        sampler = _TaskSampler(_Dataset(3))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pth"
            _save_checkpoint(
                graph,
                optimizer,
                path,
                iteration=2,
                reward_baseline=0.4,
                task_sampler=sampler,
            )
            loaded = _load_checkpoint(graph, str(path))
            self.assertEqual(loaded["schema"], _checkpoint_schema(graph))
            self.assertEqual(loaded["iteration"], 2)

            graph.domain = "mmlupro"
            with self.assertRaises(RuntimeError):
                _load_checkpoint(graph, str(path))

            graph.domain = "mmlu"
            graph.node_feature_dim = 5
            with self.assertRaises(RuntimeError):
                _load_checkpoint(graph, str(path))


class _TrainingGraph:
    memory_scope = "none"
    llm_name = "mock"
    fail_baseline = False
    fail_ablation = False
    ablated_answer = "A"
    baseline_answer = "A"
    executed_edges = [("A", "B")]
    confirmation_status = "confirmed"
    confirmation_calls = 0

    def __init__(self):
        self.vgae = torch.nn.Linear(1, 1)
        self.nodes = OrderedDict((role, SimpleNamespace(role=role)) for role in ["A", "B"])
        self.potential_spatial_edges = [("A", "B")]
        self.spatial_masks = torch.ones(1)
        self.last_mean_prob_matrix = torch.full((2, 2), 0.5, requires_grad=True)
        self.last_prob_matrix = torch.full((2, 2), 0.6, requires_grad=True)
        self.kl_loss = torch.tensor(0.0)

    async def node_run(self, *args, **kwargs):
        failed = self.fail_ablation if kwargs.get("disabled_edge_roles") else self.fail_baseline
        self.last_execution_failures = ["A"] if failed else []
        answer = self.ablated_answer if kwargs.get("disabled_edge_roles") else self.baseline_answer
        return [answer], self.last_mean_prob_matrix.sum(), [[0, 0.5], [0, 0]]


class InvalidTrainingExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_graph_records_empty_and_masked_agent_outputs(self):
        for agent_output, masked_failure, final_output, expected in [
            ("", False, "A", ["A"]),
            ("fallback apology", True, "A", ["A"]),
            ("reasoning", False, " ", ["decision_node"]),
            ("reasoning", False, "A", []),
        ]:
            with self.subTest(agent_output=agent_output, final_output=final_output):
                node = SimpleNamespace(
                    id="a", role="A", outputs=[agent_output],
                    spatial_predecessors=[], spatial_successors=[],
                    last_execution_failed=masked_failure, execute=lambda *a, **kw: None,
                )
                graph = Graph.__new__(Graph)
                graph.nodes = {"a": node}
                graph.memory_scope = "none"
                graph.detect_state_race = False
                graph.decision_node = SimpleNamespace(
                    outputs=[final_output], execute=lambda *a, **kw: None,
                )
                graph.generate_spatial_logits = lambda *a: None
                graph.construct_spatial_connection = lambda *a, **kw: (torch.tensor(0.0), [[0]])
                graph.update_memory = lambda: None
                graph.connect_decision_node = lambda *a: None
                await graph.node_run({"task": "question"}, ["A"])
                self.assertEqual(graph.last_execution_failures, expected)

    async def run_batch(self, graph, num_rounds=1):
        dataset = SimpleNamespace(
            record_to_input=lambda record: {"task": "question"},
            record_to_target_answer=lambda record: "A",
            str_task_to_input=lambda task: {"task": task},
            postprocess_answer=lambda raw: raw[0],
        )

        async def selector(tasks, domain):
            return {"question": ["A", "B"]}, {"question": [0.8, 0.8]}, []

        async def replay(pre, baseline, input_dict, roles, edge, temperature):
            return {"operation": "remove" if edge in graph.executed_edges else "add",
                    "affected_roles": [edge[1]], "reused_roles": [edge[0]],
                    "failed_nodes": ["B"] if graph.fail_ablation else [],
                    "answer": [graph.ablated_answer]}

        async def confirm(pre, baseline, input_dict, roles, edge, temperature, delta, evaluate):
            graph.confirmation_calls += 1
            status = graph.confirmation_status
            return {"status": status, "delta": delta if status == "confirmed" else 0,
                    "label": float(delta > 0) if status == "confirmed" else None}

        with patch("ExperimentDy.train_mmlu_vgae.extract_executed_edges", return_value=[
            {"source_role": s, "target_role": t} for s, t in graph.executed_edges
        ]), patch("ExperimentDy.train_mmlu_vgae.log_topology_trace"), patch(
            "ExperimentDy.train_mmlu_vgae.replay_intervention", side_effect=replay
        ), patch("ExperimentDy.train_mmlu_vgae.confirm_intervention", side_effect=confirm):
            return await _run_training_batch(
                graph, dataset, selector, [{}], num_rounds=num_rounds,
                density_threshold=0.5, training_edge_epsilon=0.1,
                ablation_top_k=1, communication_loss_weight=1.0,
                communication_blend=0.1, sparsity_loss_weight=0.01,
                edge_cost_weight=0.05, ablation_interval=1,
                reward_baseline=0.5, iteration=1, llm_temperature=0.0,
            )

    async def test_failed_agent_excludes_even_nonempty_final_answer(self):
        graph = _TrainingGraph()
        graph.fail_baseline = True
        result = await self.run_batch(graph)
        self.assertIsNone(result["loss"])
        self.assertEqual(result["reward_count"], 0)
        self.assertEqual(result["processed_tasks"], 0)
        self.assertEqual(result["invalid_tasks"], 1)

    async def test_failed_ablation_has_no_supervision_but_keeps_valid_task(self):
        graph = _TrainingGraph()
        graph.fail_ablation = True
        result = await self.run_batch(graph)
        self.assertEqual(result["invalid_ablations"], 1)
        self.assertEqual(result["avg_communication"], 0.0)
        self.assertEqual(result["reward_count"], 1)
        self.assertIsNotNone(result["loss"])
        result["loss"].backward()

    async def test_valid_ablation_still_provides_supervision(self):
        graph = _TrainingGraph()
        graph.ablated_answer = "B"
        result = await self.run_batch(graph)
        self.assertEqual(result["invalid_tasks"], 0)
        self.assertEqual(result["invalid_ablations"], 0)
        self.assertGreater(result["avg_communication"], 0.0)

    async def test_equal_correct_answers_do_not_push_edge_down(self):
        graph = _TrainingGraph()
        result = await self.run_batch(graph)
        self.assertEqual(result["avg_communication"], 0.0)
        self.assertEqual(result["communication_counts"], {"positive": 0, "negative": 0, "tie": 1})
        self.assertEqual(graph.confirmation_calls, 0)

    async def test_unconfirmed_positive_is_excluded_from_communication_loss(self):
        for status in ("tie", "conflict", "invalid"):
            graph = _TrainingGraph()
            graph.ablated_answer = "B"
            graph.confirmation_status = status
            result = await self.run_batch(graph)
            self.assertEqual(result["communication_counts"]["positive"], 1)
            self.assertEqual(result["confirmation_counts"][status], 1)
            self.assertEqual(result["avg_communication"], 0.)
            self.assertEqual(graph.confirmation_calls, 1)

    async def test_addition_to_empty_graph_corrects_answer_and_has_positive_label(self):
        graph = _TrainingGraph()
        graph.executed_edges = []
        graph.baseline_answer = "B"
        result = await self.run_batch(graph)
        self.assertEqual(result["communication_counts"], {"positive": 1, "negative": 0, "tie": 0})
        self.assertGreater(result["avg_communication"], 0)
        result["loss"].backward()

    async def test_harmful_addition_has_negative_not_positive_label(self):
        graph = _TrainingGraph()
        graph.executed_edges = []
        graph.ablated_answer = "B"
        result = await self.run_batch(graph)
        self.assertEqual(result["communication_counts"], {"positive": 0, "negative": 1, "tie": 0})

    async def test_multiround_local_replay_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "num_rounds=1"):
            await self.run_batch(_TrainingGraph(), num_rounds=2)

    async def test_temporal_local_replay_is_rejected(self):
        graph = _TrainingGraph()
        graph.optimized_temporal = True
        with self.assertRaisesRegex(ValueError, "temporal"):
            await self.run_batch(graph)


if __name__ == "__main__":
    unittest.main()
