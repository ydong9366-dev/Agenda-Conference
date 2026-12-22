import unittest
import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from AgentSelection.dataset_config import build_agent_specs, normalize_dataset_name
from PrePrune.prompt import PromptSetRegistry


class MemoryArenaAgentPoolTests(unittest.TestCase):
    def test_mathphys_pool_excludes_unneeded_specialists(self):
        prompt, agents = build_agent_specs("memoryarena_mathphys")
        names = {agent.name for agent in agents}
        self.assertEqual(names, {
            "Task Dependency Analyst", "Memory Analyst", "Mathematical Reasoner",
            "Physical Reasoner", "Inspector"})
        self.assertEqual(len(agents), 5)
        for source, target in prompt.get_role_connection():
            self.assertIn(source, names)
            self.assertIn(target, names)

    def test_aliases_and_stable_pool(self):
        for alias in ("MemoryArena", "memoryarena", "memory-arena", "memory_arena"):
            self.assertEqual(normalize_dataset_name(alias), "memoryarena")
            prompt, agents = build_agent_specs(alias, {"memoryarena_0": 0.8})
            self.assertEqual(len(agents), 8)
            self.assertEqual(len({agent.name for agent in agents}), 8)
            self.assertEqual([a.agent_id for a in agents],
                             [f"memoryarena_{i}" for i in range(8)])
            self.assertEqual(agents[0].score, 0.8)
            self.assertEqual(agents[0].score_source, "historical")
            self.assertTrue(all(a.score == 0.5 and a.score_source == "neutral_default"
                                for a in agents[1:]))
            self.assertEqual(prompt.split_critical_role_label(), ([], []))

    def test_all_roles_have_prompts_memory_and_valid_connections(self):
        prompt, agents = build_agent_specs("memoryarena")
        names = {a.name for a in agents}
        self.assertEqual(set(prompt.get_role_num()), names)
        self.assertEqual(set(prompt.get_conclude_knowledge_format()), names)
        for agent in agents:
            self.assertTrue(agent.description)
            self.assertTrue(prompt.get_description(agent.name))
            self.assertEqual(prompt.get_analyze_constraint(agent.name),
                             prompt.get_constraint(agent.name))
            self.assertIn("test task", prompt.get_answer_prompt("test task", agent.name))
            schema = prompt.conclude_knowledge_format(agent.name)
            self.assertEqual(set(schema), {"profile", "working_memory", "knowledge", "reflection"})
            schema["working_memory"]["session_facts"].append("mutation")
            self.assertEqual(prompt.conclude_knowledge_format(agent.name)
                             ["working_memory"]["session_facts"], [])
        for source, target in prompt.get_role_connection():
            self.assertIn(source, names)
            self.assertIn(target, names)
            self.assertNotEqual(source, target)
        self.assertEqual({prompt.get_role() for _ in agents}, names)
        self.assertTrue(PromptSetRegistry.get("memoryarena").get_decision_constraint())

    def test_agent_runner_messages_without_api(self):
        from AgentSelection.agent_runner import AgentRunner

        prompt, agents = build_agent_specs("memoryarena")
        runner = object.__new__(AgentRunner)
        runner.prompt_set = prompt
        for agent in agents:
            messages = runner._build_messages("Current session only", agent.name)
            self.assertIn(agent.name, messages[0]["content"])
            self.assertIn("Current session only", messages[1]["content"])


class MemoryArenaNodeTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(importlib.util.find_spec("class_registry"),
                         "Agent runtime requires the existing class-registry dependency")
    async def test_existing_agents_accept_pool_and_optional_memory(self):
        from PrePrune.agents.analyze_agent import AnalyzeAgent
        from PrePrune.agents.final_decision import FinalRefer
        from PrePrune.llm.llm_registry import LLMRegistry

        _, specs = build_agent_specs("memoryarena")
        llm = Mock()
        llm.agen = AsyncMock(return_value="Supported proposal")
        outputs = {}
        with patch.object(LLMRegistry, "get", return_value=llm):
            for spec in specs:
                node = AnalyzeAgent(role=spec.name, domain="memoryarena", llm_name="mock")
                self.assertEqual(Path(node.memory_file).parts[-2:],
                                 ("memoryarena", "intrinsic_memory.json"))
                _, plain = node._process_inputs({"task": "Current task"}, {}, {})
                self.assertNotIn("earlier fact", plain)
                result = await node._async_execute(
                    {"task": "Current task", "IMemory": ["earlier fact"]}, outputs, {})
                self.assertIn("earlier fact", node.last_prompt["user"])
                if outputs:
                    self.assertIn("Supported proposal", node.last_prompt["user"])
                outputs[spec.agent_id] = {"role": spec.name, "output": result}
            decision = FinalRefer(domain="memoryarena", llm_name="mock")
            system, user = decision._process_inputs({"task": "Current task"}, outputs, {})
            self.assertIn("MemoryArena", system)
            self.assertIn("Current task", user)
            for spec in specs:
                self.assertIn(spec.agent_id, user)


if __name__ == "__main__":
    unittest.main()
