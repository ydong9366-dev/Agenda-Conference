import asyncio
import copy
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from ExperimentDy.memoryarena_data import (
    SUBSETS, SPLITS, build_manifest, load_manifest, read_groups, reduce_train_manifest, score_tasks,
    session_prompt, validated_score_splits,
)
from ExperimentDy.memoryarena_official_server import OfficialRuntime, parse_action
from ExperimentDy.train_memoryarena_vgae import rollout_group, trajectory_loss, validate_checkpoint_contract, validate_selection_manifest


def fixture_groups():
    groups = {}
    for subset in SUBSETS:
        for index in range(8):
            key = f"{subset}:{index}"
            row = {"id": index, "questions": [f"{subset} question {index}"],
                   "answers": ["SECRET_TARGET"], "backgrounds": ["visible background"],
                   "base_person": {"name": "Base", "daily_plans": []}}
            groups[key] = {"subset": subset, "group_id": key, "record": row}
    return groups


class DataTests(unittest.TestCase):
    def test_selection_reuse_accepts_only_verified_training_subsets(self):
        from ExperimentDy.memoryarena_data import digest
        groups = fixture_groups()
        original = build_manifest(groups)
        smaller = reduce_train_manifest(original, groups, 10)
        provenance = {"manifest_hash": digest(original), "roles_hash": "roles"}
        validate_selection_manifest(provenance, original, "roles")
        validate_selection_manifest(provenance, smaller, "roles", original)
        with self.assertRaises(ValueError):
            validate_selection_manifest(provenance, smaller, "roles")
        with self.assertRaises(ValueError):
            validate_selection_manifest(provenance, smaller, "changed", original)
        for changed in ("source", "train", "validation", "test"):
            invalid = copy.deepcopy(smaller)
            if changed == "source":
                invalid["source_sha256"] = "changed"
            elif changed == "train":
                invalid["splits"]["train"].append(original["splits"]["test"][0])
            else:
                invalid["splits"][changed] = invalid["splits"][changed][1:]
            with self.assertRaises(ValueError):
                validate_selection_manifest(provenance, invalid, "roles", original)

    def test_reduced_train_manifest_is_stratified_and_covers_excluded_groups(self):
        groups = fixture_groups()
        manifest = build_manifest(groups)
        reduced = reduce_train_manifest(manifest, groups, 10)
        self.assertEqual(len(reduced["splits"]["train"]), 10)
        self.assertEqual(len(reduced["excluded_groups"]), len(manifest["splits"]["train"]) - 10)
        covered = [key for split in SPLITS for key in reduced["splits"][split]]
        covered += reduced["excluded_groups"]
        self.assertEqual(set(covered), set(groups))
        self.assertEqual(len(covered), len(set(covered)))
        smaller = reduce_train_manifest(reduced, groups, 5)
        covered = [key for split in SPLITS for key in smaller["splits"][split]]
        covered += smaller["excluded_groups"]
        self.assertEqual(set(covered), set(groups))
        self.assertEqual(len(covered), len(set(covered)))
        self.assertTrue(set(smaller["splits"]["train"]).issubset(reduced["splits"]["train"]))
        self.assertEqual(smaller["splits"]["validation"], manifest["splits"]["validation"])
        self.assertEqual(smaller["splits"]["test"], manifest["splits"]["test"])

    def test_checkpoint_contract_rejects_different_data_and_training_schedule(self):
        saved = {"manifest": "original", "epochs": 1, "memory": "session"}
        validate_checkpoint_contract(saved, saved)
        with self.assertRaises(ValueError):
            validate_checkpoint_contract(saved, {**saved, "epochs": 2})
        validate_checkpoint_contract(saved, {**saved, "epochs": 2}, evaluation=True)
        with self.assertRaises(ValueError):
            validate_checkpoint_contract(saved, {**saved, "manifest": "changed"}, evaluation=True)

    def test_predefined_mlp_training_and_prediction(self):
        from AgentSelection.score_mlp.train import train_model
        from AgentSelection.score_mlp.dataset import EmbeddingPreprocessor
        from sklearn.feature_extraction.text import TfidfVectorizer
        rows = [{"dataset": "memoryarena", "split": split, "task_id": f"task{index}",
                 "agent_id": f"agent{index}", "agent_description": "reasoning specialist",
                 "task_text": f"solve a mathematical task {index}", "hybrid_score": .2 + index * .1,
                 "cosine_score": .5} for index, split in enumerate(SPLITS)]
        encoder = EmbeddingPreprocessor(backend="tfidf", vectorizer=TfidfVectorizer().fit(
            [r["task_text"] for r in rows] + ["reasoning specialist"]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(EmbeddingPreprocessor, "fit", return_value=encoder):
            path = Path(tmp) / "scores.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            summary = train_model(path, Path(tmp) / "model", epochs=2, device_name="cpu",
                                  predefined_rows=tuple([[r] for r in rows]))
            self.assertEqual(summary["split_strategy"], "predefined")
            self.assertEqual(summary["train_rows"], 1)
            self.assertEqual(summary["test_rows"], 1)
            self.assertTrue((Path(tmp) / "model/model.pt").is_file())
            from AgentSelection.score_mlp.predict import CompatibilityScorePredictor
            prediction = CompatibilityScorePredictor(Path(tmp) / "model", "cpu").predict(
                rows[2]["task_text"], [rows[2]])
            self.assertTrue(0 <= prediction[0]["compatibility_score"] <= 1)

    def test_duplicate_groups_stay_together_and_no_targets_in_score_tasks(self):
        groups = fixture_groups()
        groups["formal_reasoning_math:7"]["record"]["questions"] = groups["formal_reasoning_math:0"]["record"]["questions"][:]
        manifest = build_manifest(groups)
        locations = {key: split for split, keys in manifest["splits"].items() for key in keys}
        self.assertEqual(locations["formal_reasoning_math:7"], locations["formal_reasoning_math:0"])
        self.assertEqual(manifest, build_manifest(groups))
        for task in score_tasks(manifest, groups):
            self.assertNotIn("SECRET_TARGET", task.prompt)
            self.assertIsNone(task.reference_answer)

    def test_score_rows_cannot_cross_manifest_split(self):
        from AgentSelection.dataset_config import build_agent_specs
        groups = fixture_groups()
        manifest = build_manifest(groups)
        rows = [{"dataset": t.dataset, "split": t.split, "task_id": t.task_id,
                 "task_text": t.prompt, "agent_id": a.agent_id,
                 "agent_description": a.description, "hybrid_score": .5, "cosine_score": .5}
                for t in score_tasks(manifest, groups)
                for a in build_agent_specs("memoryarena")[1]]
        parts = validated_score_splits(rows, manifest, groups)
        self.assertTrue(all(parts))
        with self.assertRaises(ValueError):
            validated_score_splits(rows[:-1], manifest, groups)
        rows[0]["split"] = "test" if rows[0]["split"] != "test" else "train"
        with self.assertRaises(ValueError):
            validated_score_splits(rows, manifest, groups)

    def test_changed_source_and_overlap_rejected(self):
        groups = fixture_groups()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for subset in SUBSETS:
                p = root / subset / "data.jsonl"
                p.parent.mkdir()
                p.write_text("\n".join(json.dumps(g["record"]) for g in groups.values()
                                       if g["subset"] == subset), encoding="utf-8")
            manifest = build_manifest(read_groups(root))
            p = root / "manifest.json"
            p.write_text(json.dumps(manifest))
            load_manifest(p, root)
            manifest["splits"]["test"].append(manifest["splits"]["train"][0])
            p.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                load_manifest(p, root)


class FakeNode:
    def __init__(self, role):
        self.role = self.id = role
        self.spatial_successors = []
        self.memory = []

    def update_memorybank(self, experience, schema, **kwargs):
        self.memory.append(experience)


class FakeGraph:
    def __init__(self, memory="session"):
        self.vgae = torch.nn.Linear(1, 1, bias=False)
        self.memory_scope = memory
        self.nodes = {r: FakeNode(r) for r in ("A", "B")}
        self.node_format_json = {r: {} for r in self.nodes}
        self.last_execution_failures = []
        self.seen = []

    def __deepcopy__(self, memo):
        graph = FakeGraph(self.memory_scope)
        graph.vgae = memo[id(self.vgae)]
        graph.seen = self.seen  # External audit log only; not input to the policy.
        return graph

    def import_memory_state(self, memory):
        for role in self.nodes:
            self.nodes[role].memory = copy.deepcopy(memory.get(role, []))

    def export_memory_state(self):
        return {role: copy.deepcopy(n.memory) for role, n in self.nodes.items()}

    async def node_run(self, task, roles, *args, **kwargs):
        self.seen.append((task["task"], self.export_memory_state()))
        value = self.vgae(torch.ones(1, 1)).squeeze()
        self.kl_loss = value.square()
        return ['{"type":"final","answer":"predicted"}'], value, None


class FakeEnvironment:
    def __init__(self, failure=False, done=True):
        self.started, self.closed = [], []
        self.failure, self.done = failure, done

    def call(self, path, **body):
        if path == "/start":
            self.started.append(body["index"])
            return {"session_id": str(len(self.started)), "observation": "public observation", "instruction": "final JSON"}
        if path == "/close":
            self.closed.append(body["session_id"])
            return {}
        if self.failure:
            raise RuntimeError("backend failure")
        return {"done": self.done, "observation": "visible result", "reward": 1,
                "judge_result": "SECRET_TARGET", "answers": ["SECRET_TARGET"]}


class RolloutTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_vgae_and_agents_optimize_with_mock_external_services(self):
        import numpy as np
        from PrePrune.graph.vgae_graph import Graph
        from PrePrune.llm.llm_registry import LLMRegistry
        import PrePrune.agents.analyze_agent

        roles = ["Mathematical Reasoner", "Inspector"]
        llm = Mock()
        llm.gen.return_value = '{"type":"final","answer":"candidate"}'
        group = fixture_groups()["formal_reasoning_math:0"]
        with patch.object(LLMRegistry, "get", return_value=llm), patch(
                "PrePrune.graph.vgae_graph.get_sentence_embedding", return_value=np.full(384, .1)), torch.random.fork_rng():
            graph = Graph(domain="memoryarena", llm_name="mock", agent_names=["AnalyzeAgent"]*2,
                          decision_method="FinalRefer", optimized_spatial=True, memory_scope="session",
                          node_kwargs=[{"role": r} for r in roles])
            optimizer = torch.optim.Adam(graph.vgae.parameters(), lr=.001)
            before = [p.detach().clone() for p in graph.vgae.parameters()]
            samples = [await rollout_group(graph, group, [(roles, [.6, .7])], FakeEnvironment(),
                                           max_steps=1, epsilon=.1, temperature=0) for _ in range(2)]
            loss, _, _ = trajectory_loss(samples, .01, 2e-5)
            loss.backward()
            optimizer.step()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, graph.vgae.parameters())))
            self.assertTrue(all(not node.memory_bank for node in graph.nodes.values()))

    async def test_order_isolation_no_label_leak_and_no_memory_control(self):
        group = fixture_groups()["formal_reasoning_math:0"]
        group["record"]["questions"] *= 2
        group["record"]["answers"] *= 2
        group["record"]["backgrounds"] *= 2
        for scope in ("none", "session"):
            graph, env = FakeGraph(scope), FakeEnvironment()
            for _ in range(2):
                await rollout_group(graph, group, [(["A", "B"], [.5, .5])] * 2, env,
                                    max_steps=2, epsilon=.1, temperature=0)
            self.assertEqual(env.started, [0, 1, 0, 1])
            self.assertEqual(len(env.closed), 4)
            for text, memory in graph.seen:
                self.assertNotIn("SECRET_TARGET", text + json.dumps(memory))
            self.assertFalse(graph.seen[0][1]["A"])
            self.assertFalse(graph.seen[2][1]["A"])
            self.assertEqual(bool(graph.seen[1][1]["A"]), scope == "session")
            self.assertTrue(all(not n.memory for n in graph.nodes.values()))

    async def test_backend_error_closes_session_and_does_not_become_reward(self):
        env = FakeEnvironment(failure=True)
        with self.assertRaises(RuntimeError):
            await rollout_group(FakeGraph(), fixture_groups()["formal_reasoning_math:0"],
                                [(["A", "B"], [.5, .5])], env,
                                max_steps=2, epsilon=.1, temperature=0)
        self.assertEqual(len(env.closed), 1)

    async def test_valid_budget_exhaustion_is_zero_reward(self):
        result = await rollout_group(FakeGraph(), fixture_groups()["formal_reasoning_math:0"],
                                     [(["A", "B"], [.5, .5])], FakeEnvironment(done=False),
                                     max_steps=2, epsilon=.1, temperature=0)
        self.assertEqual(result["rewards"], [0])
        self.assertFalse(result["sessions"][0]["completed"])

    def test_policy_gradient_changes_parameter(self):
        parameter = torch.nn.Parameter(torch.tensor(.2))
        optimizer = torch.optim.Adam([parameter], lr=.01)
        rollouts = [{"rewards": [1., 1.], "log_probs": [torch.log(torch.sigmoid(parameter))],
                     "kls": [parameter.square()], "density": .5},
                    {"rewards": [0., 0.], "log_probs": [torch.log(1-torch.sigmoid(parameter))],
                     "kls": [parameter.square()], "density": .5}]
        loss, rewards, advantages = trajectory_loss(rollouts, .01, 0)
        loss.backward()
        optimizer.step()
        self.assertGreater(parameter.item(), .2)
        self.assertEqual(advantages, [1., -1.])


class OfficialAdapterTests(unittest.TestCase):
    def runtime(self, subset, target="SECRET_TARGET"):
        runtime = object.__new__(OfficialRuntime)
        runtime.config = {"search_judge_model": "mock"}
        runtime.active = {"id": {"subset": subset, "target": target, "question": "query", "name": "Alice"}}
        runtime.math = Mock()
        runtime.travel_tools = Mock()
        runtime.searcher = Mock()
        runtime.judge_client = Mock()
        return runtime

    def test_reasoning_uses_official_judge_and_invalid_verdict_fails(self):
        for subset in ("formal_reasoning_math", "formal_reasoning_phys"):
            runtime = self.runtime(subset)
            runtime.math.judge.return_value = (True, "yes")
            result = runtime.step("id", '{"type":"final","answer":"candidate"}')
            runtime.math.judge.assert_called_once_with("candidate", "SECRET_TARGET", "query")
            self.assertEqual(result["reward"], 1)
            self.assertNotIn("SECRET_TARGET", json.dumps(result))
        runtime = self.runtime("formal_reasoning_math")
        runtime.math.judge.return_value = (False, "service unavailable")
        with self.assertRaises(RuntimeError):
            runtime.step("id", '{"type":"final","answer":"candidate"}')

    def test_travel_and_search_tool_calls(self):
        runtime = self.runtime("group_travel_planner")
        runtime.travel_tools.execute.return_value = "real tool observation"
        result = runtime.step("id", json.dumps({"type": "tool", "name": "CitySearch", "arguments": {"state": "CA"}}))
        self.assertFalse(result["done"])
        runtime.travel_tools.execute.assert_called_once_with("CitySearch", {"state": "CA"})
        runtime = self.runtime("progressive_search")
        runtime.searcher.search.return_value = [{"docid": "D1", "text": "evidence"}]
        runtime.step("id", '{"type":"tool","name":"search","arguments":{"query":"clue"}}')
        runtime.searcher.search.assert_called_once_with("clue", 10)

    def test_shopping_hides_target_fields_and_uses_official_reward(self):
        runtime = self.runtime("bundled_shopping")
        runtime.catalog = types.SimpleNamespace(name_by_asin={"SECRET_TARGET": "target name", "ACTUAL": "bought name"})
        env = Mock()
        runtime.active["id"].update(env=env, gt_step={"target_asin": "SECRET_TARGET"})
        env.step.return_value = ({"state": "SECRET_TARGET", "purchases": [{"asin": "ACTUAL"}]},
                                 None, True, {"final_state": "SECRET_TARGET"})
        reward_module = types.ModuleType("rewards")
        reward_module.compute_reward_for_step = Mock(return_value={"reward": .75, "success": False})
        summary_module = types.ModuleType("summary")
        summary_module.summarize_step_from_final_state = Mock(return_value={"purchased_asin": "ACTUAL"})
        with patch.dict("sys.modules", {
            "env.env_systems.web_shopping_env.runtime.reward_helpers": reward_module,
            "env.env_systems.web_shopping_env.runtime.runner.summary_build": summary_module,
        }):
            result = runtime.step("id", "click[Buy Now]")
        self.assertEqual(result["reward"], .75)
        self.assertNotIn("SECRET_TARGET", json.dumps(result))
        self.assertIn("ACTUAL", json.dumps(result))

    def test_json_action_rejects_ambiguous_output(self):
        with self.assertRaises(ValueError):
            parse_action('Some reasoning {"type":"final","answer":"x"}')
        self.assertEqual(parse_action('```json\n{"type":"final","answer":"x"}\n```')["answer"], "x")

    def test_travel_and_search_final_rewards_use_official_graders(self):
        travel_parse = types.ModuleType("travel")
        travel_parse._parse_person_plan_from_result = Mock(return_value=[{"day": 1}])
        travel_eval = types.ModuleType("travel_eval")
        travel_eval.check_person_full_pass = Mock(return_value=True)
        search_module = types.ModuleType("search")
        search_module.BrowseCompPlusEnvironment = Mock()
        grader = search_module.BrowseCompPlusEnvironment.evaluate_answer_with_judge
        grader.return_value = {"correct": True, "confidence": 0, "parse_error": False}
        with patch.dict("sys.modules", {
            "env.env_systems.travel_env": travel_parse,
            "env.env_systems.travel_planner_env.eval": travel_eval,
            "env.env_systems.browsecomp_plus_env": search_module,
        }):
            for subset in ("group_travel_planner", "progressive_search"):
                runtime = self.runtime(subset)
                result = runtime.step("id", '{"type":"final","answer":"candidate"}')
                self.assertEqual(result["reward"], 1)
                self.assertNotIn("SECRET_TARGET", json.dumps(result))
            travel_eval.check_person_full_pass.assert_called_once_with("SECRET_TARGET", [{"day": 1}])
            grader.assert_called_once()
            grader.return_value = {"parse_error": True}
            with self.assertRaises(RuntimeError):
                self.runtime("progressive_search").step("id", '{"type":"final","answer":"candidate"}')


if __name__ == "__main__":
    unittest.main()
