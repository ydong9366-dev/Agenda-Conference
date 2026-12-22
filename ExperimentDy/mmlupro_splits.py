"""Create and load a fixed, custom MMLU-Pro experiment split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from datasets.mmlupro_dataset import MMLUProDataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "datasets/MMLU-Pro/splits/agenda_25_per_category.json"
SOURCE = ROOT / "datasets/MMLU-Pro/test.csv"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def build_manifest(frame, excluded_ids, seed=42):
    if frame.question_id.duplicated().any():
        raise ValueError("Duplicate question IDs in source")
    rng = np.random.default_rng(seed)
    splits = {name: [] for name in ("train", "validation", "test")}
    counts = {"train": 25, "validation": 10, "test": 100}
    eligible = frame[~frame.question_id.isin(excluded_ids)]
    for category in sorted(frame.category.unique()):
        ids = sorted(eligible.loc[eligible.category == category, "question_id"].tolist())
        if len(ids) < sum(counts.values()):
            raise ValueError(f"Insufficient unused questions in {category}")
        ids = rng.permutation(ids).tolist()
        offset = 0
        for name, count in counts.items():
            splits[name].extend(ids[offset:offset + count])
            offset += count
    for name in splits:
        rng.shuffle(splits[name])
    return {
        "version": 1, "seed": seed, "source": "test.csv",
        "protocol": "Custom split; official validation reserved for development",
        "source_sha256": digest(frame.fillna("").to_dict("records")),
        "per_category": counts, "excluded_ids": sorted(excluded_ids),
        "splits": splits,
    }


def previously_used_ids(frame):
    # Match the question prefix even when historical option parsing was broken.
    used_questions = set()
    by_question = {str(row.question).strip(): int(row.question_id)
                   for row in frame.itertuples()}
    paths = sorted((ROOT / "result/topology_traces").glob("*.jsonl"))
    dump = ROOT / "result/eval_dataset_mmlupro_agent_selection.json"
    for path in paths + ([dump] if dump.exists() else []):
        if path.suffix == ".jsonl":
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            records = [row for row in records if row.get("domain") == "mmlupro"]
        else:
            records = json.loads(path.read_text(encoding="utf-8"))
        for row in records:
            task = row.get("task", row.get("task_text", ""))
            question = task.split("\nOption A:", 1)[0].strip()
            if question in by_question:
                used_questions.add(by_question[question])
    return used_questions


def load_split(name, manifest_path=DEFAULT_MANIFEST, subset_csv=None):
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    frame = pd.read_csv(SOURCE)
    if digest(frame.fillna("").to_dict("records")) != manifest["source_sha256"]:
        raise ValueError("MMLU-Pro source changed since split creation")
    all_ids = [qid for ids in manifest["splits"].values() for qid in ids]
    if len(all_ids) != len(set(all_ids)) or set(all_ids) & set(manifest["excluded_ids"]):
        raise ValueError("Split overlap or excluded questions found")
    dataset = MMLUProDataset.__new__(MMLUProDataset)
    dataset._split = name
    dataset._total_df = frame.set_index("question_id", drop=False).loc[
        manifest["splits"][name]
    ].reset_index(drop=True)
    dataset.manifest_hash = digest(manifest)
    dataset.split_metadata = {"manifest_hash": dataset.manifest_hash,
                              "split": name, "seed": manifest["seed"]}
    if subset_csv is not None:
        subset = pd.read_csv(subset_csv)
        if ("question_id" not in subset or subset.empty
                or subset.question_id.duplicated().any()):
            raise ValueError("Subset CSV must contain unique question IDs")
        if not set(subset.question_id) <= set(dataset._total_df.question_id):
            raise ValueError("Subset CSV contains questions outside the selected split")
        expected = dataset._total_df.set_index("question_id", drop=False).loc[
            subset.question_id
        ].reset_index(drop=True)
        if (list(subset.columns) != list(expected.columns)
                or digest(subset.fillna("").to_dict("records"))
                != digest(expected.fillna("").to_dict("records"))):
            raise ValueError("Subset CSV content differs from the original questions")
        dataset._total_df = expected
        print(f"[MMLU-Pro subset] file={subset_csv}; questions={len(expected)}")
    print(f"[MMLU-Pro custom split] {name}: {len(dataset)} questions; manifest={path}")
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Preserving existing split: {args.output}")
    frame = pd.read_csv(SOURCE)
    excluded = previously_used_ids(frame)
    manifest = build_manifest(frame, excluded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
    print(f"Excluded {len(excluded)} previously used questions")
    for name, ids in manifest["splits"].items():
        print(f"{name}: {len(ids)}")
    print(args.output)


if __name__ == "__main__":
    main()
