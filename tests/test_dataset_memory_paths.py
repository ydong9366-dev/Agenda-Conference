import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PrePrune.graph.node import Node


class DatasetMemoryTests(unittest.TestCase):
    def make_node(self, domain):
        with patch.object(Node, "__abstractmethods__", frozenset()):
            node = Node(id="test", domain=domain)
        node.role = "Doctor"
        return node

    def test_paths_and_aliases(self):
        for domain in ["mmlu", "mmlupro", "gsm8k", "humaneval"]:
            node = self.make_node(domain)
            self.assertEqual(Path(node.memory_file).parts[-3:],
                             ("Memory", domain, "intrinsic_memory.json"))
            self.assertEqual(Path(node.get_role_memory_file()).parts[-3:],
                             (domain, "roles", "Doctor.json"))
        self.assertEqual(self.make_node("MMLU-Pro").memory_file,
                         self.make_node("mmlupro").memory_file)

    def test_round_trip_isolation_and_no_legacy_fallback(self):
        for layout in ["global", "role_files"]:
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp:
                fake_module = str(Path(tmp) / "PrePrune" / "graph" / "node.py")
                with patch("PrePrune.graph.node.__file__", fake_module):
                    legacy = Path(tmp) / "Memory" / "intrinsic_memory.json"
                    legacy.parent.mkdir()
                    legacy.write_text(json.dumps({"Doctor": {"IMemory": ["legacy"]}}))
                    for domain in ["mmlu", "mmlupro", "gsm8k", "humaneval"]:
                        node = self.make_node(domain)
                        node.get_persistent_memory(layout)
                        self.assertEqual(node.memory_bank, [])
                        node.memory_bank = [domain]
                        node.cmemory_bank = {"Lawyer": [domain]}
                        if layout == "global":
                            node.save_memory_to_persistent()
                        else:
                            node.save_memory_to_role_file_unlocked()
                    for domain in ["mmlu", "mmlupro", "gsm8k", "humaneval"]:
                        node = self.make_node(domain)
                        node.get_persistent_memory(layout)
                        self.assertEqual(node.memory_bank, [domain])
                        self.assertEqual(node.cmemory_bank, {"Lawyer": [domain]})
                    self.assertEqual(json.loads(legacy.read_text()),
                                     {"Doctor": {"IMemory": ["legacy"]}})

    def test_unsafe_domain_rejected(self):
        for domain in ["../mmlu", "D:/memory", "."]:
            with self.assertRaises(ValueError):
                self.make_node(domain)


if __name__ == "__main__":
    unittest.main()
