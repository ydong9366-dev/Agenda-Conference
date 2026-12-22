"""Create the fixed 81/80 custom split of the local HumanEval dataset."""

import hashlib
import json
import random
from pathlib import Path

from ExperimentDy.humaneval_dataset import DEFAULT_EVAL_PATH, HumanEvalExperimentDataset


def main():
    source = DEFAULT_EVAL_PATH
    dataset = HumanEvalExperimentDataset(source)
    if len(dataset) != 161:
        raise ValueError("The fixed 81/80 split requires the 161-task source dataset")
    indices = list(range(len(dataset)))
    random.Random(42).shuffle(indices)
    partitions = {"train": indices[:81], "test": indices[81:]}
    outputs = {}
    manifest = {
        "version": 1, "seed": 42, "source": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "protocol": "Custom split of 161 converted HumanEval tasks; not the full official benchmark",
        "splits": {},
    }
    for name, selected in partitions.items():
        records = [dataset[index] for index in selected]
        content = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
        path = source.parent / f"{name}.jsonl"
        outputs[path] = content.encode("utf-8")
        manifest["splits"][name] = {
            "file": path.name, "count": len(records), "source_indices": selected,
            "task_ids": [record.get("task_id", record.get("name")) for record in records],
            "sha256": hashlib.sha256(outputs[path]).hexdigest(),
        }
    manifest_path = source.parent / "split_81_80_seed42.json"
    outputs[manifest_path] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    # An identical rerun is safe; never silently replace an existing partition.
    for path, content in outputs.items():
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Existing split differs: {path}")
    for path, content in outputs.items():
        if not path.exists():
            path.write_bytes(content)
    train = HumanEvalExperimentDataset(source.parent / "train.jsonl")
    test = HumanEvalExperimentDataset(source.parent / "test.jsonl")
    train.assert_disjoint(test)
    assert len(train) == 81 and len(test) == 80
    assert set(partitions["train"]) | set(partitions["test"]) == set(range(161))
    print(f"HumanEval custom split: train={len(train)}, test={len(test)}, overlap=0, seed=42")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
