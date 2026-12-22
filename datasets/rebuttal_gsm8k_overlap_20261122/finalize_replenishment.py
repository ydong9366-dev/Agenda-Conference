"""Finalize the replenished MLP partitions and verify their provenance."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from ExperimentDy.gsm8k_dataset import _question_hash


ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "04_mlp_without_gsm8k_test_overlap"
REPLENISHMENT = TARGET / "replenishment"
BACKUP = TARGET / "filtered_before_replenishment"
PARTITIONS = ("train", "validation", "test")
EXPECTED_RECORDS = {"train": 5202, "validation": 1109, "test": 1109}
EXPECTED_TASKS = {"train": 712, "validation": 152, "test": 152}


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    assert read_jsonl(temporary) == rows
    temporary.replace(path)


def task_key(row: dict) -> tuple[str, str, str]:
    return str(row["dataset"]), str(row["split"]), str(row["task_id"])


def main() -> None:
    manifest_path = ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_hashes = {
        name: manifest["files"][f"04_mlp_without_gsm8k_test_overlap/{name}.jsonl"]["sha256"]
        for name in ("all", *PARTITIONS)
    }
    for name, expected_hash in source_hashes.items():
        source = TARGET / f"{name}.jsonl"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected_hash

    assert not BACKUP.exists()
    BACKUP.mkdir()
    for name in ("all", *PARTITIONS):
        shutil.copy2(TARGET / f"{name}.jsonl", BACKUP / f"{name}.jsonl")

    supplemental = read_jsonl(REPLENISHMENT / "compatibility_scores.jsonl")
    assert len(supplemental) == 704
    assert len({(row["task_id"], row["agent_id"]) for row in supplemental}) == 704
    assert Counter(row["mlp_partition"] for row in supplemental) == {
        "train": 464,
        "validation": 120,
        "test": 120,
    }
    cleaned_supplemental = []
    for row in supplemental:
        partition = row["mlp_partition"]
        cleaned = dict(row)
        del cleaned["mlp_partition"]
        cleaned["rebuttal_mlp_partition"] = partition
        cleaned_supplemental.append(cleaned)

    completed = {}
    for partition in PARTITIONS:
        base = read_jsonl(BACKUP / f"{partition}.jsonl")
        additions = [
            row
            for row in cleaned_supplemental
            if row["rebuttal_mlp_partition"] == partition
        ]
        rows = base + additions
        assert len(rows) == EXPECTED_RECORDS[partition]
        assert len({task_key(row) for row in rows}) == EXPECTED_TASKS[partition]
        assert len({(task_key(row), row["agent_id"]) for row in rows}) == len(rows)
        completed[partition] = rows

    task_sets = [{task_key(row) for row in completed[name]} for name in PARTITIONS]
    assert not task_sets[0] & task_sets[1]
    assert not task_sets[0] & task_sets[2]
    assert not task_sets[1] & task_sets[2]

    topology_test = read_jsonl(ROOT / "03_gsm8k_topology_test/test.jsonl")
    topology_train = read_jsonl(ROOT / "02_gsm8k_topology_train/train.jsonl")
    test_hashes = {_question_hash(row["question"]) for row in topology_test}
    train_hashes = {_question_hash(row["question"]) for row in topology_train}
    completed_gsm8k_hashes = {
        _question_hash(row["task_text"])
        for rows in completed.values()
        for row in rows
        if row["dataset"] == "gsm8k"
    }
    assert not completed_gsm8k_hashes & test_hashes
    assert not completed_gsm8k_hashes & train_hashes

    for partition in PARTITIONS:
        write_jsonl(TARGET / f"{partition}.jsonl", completed[partition])
    all_rows = [row for partition in PARTITIONS for row in completed[partition]]
    assert len(all_rows) == 7420
    assert len({task_key(row) for row in all_rows}) == 1016
    write_jsonl(TARGET / "all.jsonl", all_rows)

    raw_responses = read_jsonl(REPLENISHMENT / "score_responses.jsonl")
    response_index = {}
    for response in raw_responses:
        response_index.setdefault(
            (response["task_id"], response["collected_at"]), response
        )
    supplemental_times = {
        row["task_id"]: row["collected_at"] for row in supplemental
    }
    canonical_responses = [
        response_index[(task_id, supplemental_times[task_id])]
        for task_id in sorted(supplemental_times)
    ]
    assert len(canonical_responses) == len({row["task_id"] for row in canonical_responses}) == 176
    write_jsonl(REPLENISHMENT / "score_responses_canonical.jsonl", canonical_responses)

    completed_files = {}
    for name in ("all", *PARTITIONS):
        path = TARGET / f"{name}.jsonl"
        completed_files[name] = {
            "records": len(read_jsonl(path)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    manifest["replenishment"] = {
        "status": "complete",
        "scorer_model": "deepseek-v4-pro",
        "llm_weight": 0.5,
        "added_tasks": {"train": 116, "validation": 30, "test": 30},
        "added_records": {"train": 464, "validation": 120, "test": 120},
        "completed_files": completed_files,
        "checks": {
            "records_restored_to_original_counts": True,
            "tasks_restored_to_original_counts": True,
            "partition_task_sets_disjoint": True,
            "gsm8k_topology_test_overlap": 0,
            "gsm8k_topology_train_overlap": 0,
            "unique_supplemental_task_agent_pairs": 704,
            "canonical_response_records": 176,
            "raw_response_records": len(raw_responses),
        },
        "filtered_dataset_backup": str(BACKUP.relative_to(ROOT)),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "records": {name: len(rows) for name, rows in completed.items()},
                "tasks": {
                    name: len({task_key(row) for row in rows})
                    for name, rows in completed.items()
                },
                "all_records": len(all_rows),
                "all_tasks": len({task_key(row) for row in all_rows}),
                "topology_test_overlap": 0,
                "topology_train_overlap": 0,
                "canonical_responses": len(canonical_responses),
                "raw_responses": len(raw_responses),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
