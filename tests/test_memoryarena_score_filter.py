import json
import tempfile
import unittest
from pathlib import Path

from ExperimentDy.filter_memoryarena_scores import filter_scores
from ExperimentDy.memoryarena_data import load_manifest, validated_score_splits


class MemoryArenaScoreFilterTests(unittest.TestCase):
    def test_filters_roles_and_remaps_splits(self):
        source = Path("result/memoryarena/train100/scores.jsonl")
        manifest = Path("datasets/MemoryArena/splits/agenda_mathphys_train14_seed42.json")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scores.jsonl"
            filter_scores(source, output, manifest, "memoryarena_mathphys")
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            m, groups = load_manifest(manifest)
            parts = validated_score_splits(rows, m, groups,
                                           agent_dataset="memoryarena_mathphys")
            self.assertEqual([len(part) for part in parts], [465, 0, 295])
            self.assertEqual({row["agent_id"] for row in rows},
                             {f"memoryarena_mathphys_{i}" for i in range(5)})


if __name__ == "__main__":
    unittest.main()
