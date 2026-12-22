import unittest
from unittest.mock import Mock, patch

from PrePrune.graph.node import Node
from PrePrune.agents.analyze_agent import AnalyzeAgent


class MemoryQualityTests(unittest.TestCase):
    def make_node(self):
        with patch.object(Node, "__abstractmethods__", frozenset()):
            node = Node(id="receiver", domain="mmlu")
        node.role = "Doctor"
        node.outputs = ["My reasoning"]
        return node

    def test_filter_and_preserve_meaningful_messages(self):
        node = self.make_node()
        for output in [None, "", "  ", "None", "ACCEPT", "A", "(B)",
                       "Answer: C", "The final answer is D.", "**E**"]:
            node.last_prompt = {"spatial_info": {"peer": {"role": "Peer", "output": output}}}
            node._record_cmemory("question")
        self.assertEqual(node.cmemory_bank, {})
        for output in ["42", "return x + 1", "A, because the premise implies it."]:
            node.last_prompt = {"spatial_info": {"peer": {"role": "Peer", "output": output}}}
            node._record_cmemory("question")
        self.assertEqual(len(node.cmemory_bank["Peer"]), 3)

    def test_deduplicate_across_instance_ids_and_keep_bound(self):
        node = self.make_node()
        for i in range(40):
            for peer_id in ["one", "two"]:
                node.last_prompt = {"spatial_info": {
                    peer_id: {"role": "Peer", "output": "Reasoned advice"}}}
                node._record_cmemory(str(i))
        self.assertEqual(len(node.cmemory_bank["Peer"]), 32)
        self.assertEqual(node.cmemory_bank["Peer"][0]["task"], "8")

    def test_warning_only_when_memory_is_included(self):
        agent = AnalyzeAgent.__new__(AnalyzeAgent)
        agent.role = "Doctor"
        agent.constraint = "Solve the task."
        _, plain = agent._process_inputs({"task": "question"}, {}, {})
        _, remembered = agent._process_inputs(
            {"task": "question", "IMemory": {"steps": ["check assumptions"]}}, {}, {})
        self.assertNotIn("unverified", plain)
        self.assertIn("unverified", remembered)
        self.assertIn("do not let it replace your reasoning", remembered)

    def test_summary_constraints_use_existing_single_call(self):
        agent = AnalyzeAgent.__new__(AnalyzeAgent)
        agent.prompt_set = Mock()
        agent.prompt_set.get_description.return_value = "Doctor"
        agent.llm = Mock()
        agent.llm.gen.return_value = '{"steps": []}'
        self.assertEqual(agent._execute_conclude("question", "A", {"steps": []}, "Doctor"),
                         {"steps": []})
        agent.llm.gen.assert_called_once()
        prompt = agent.llm.gen.call_args.args[0][1]["content"]
        self.assertIn("applicability conditions", prompt)
        self.assertIn("are unverified", prompt)
        self.assertIn("retain the current", prompt)
