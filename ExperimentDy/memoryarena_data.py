"""Fixed group-level splits shared by MemoryArena selection and graph training."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from datasets.memoryarena_dataset import MemoryArenaDataset

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets/MemoryArena/raw"
MANIFEST = ROOT / "datasets/MemoryArena/splits/agenda_seed42.json"
SUBSETS = ("bundled_shopping", "progressive_search", "group_travel_planner",
           "formal_reasoning_math", "formal_reasoning_phys")
SPLITS = ("train", "validation", "test")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_groups(root=RAW):
    groups = {}
    for subset in SUBSETS:
        for row in MemoryArenaDataset(Path(root) / subset / "data.jsonl"):
            key = f"{subset}:{row['id']}"
            if key in groups:
                raise ValueError(f"Duplicate task group: {key}")
            questions, answers = row.get("questions"), row.get("answers")
            if (not isinstance(questions, list) or not questions
                    or not all(isinstance(q, str) and q.strip() for q in questions)
                    or not isinstance(answers, list) or len(questions) != len(answers)):
                raise ValueError(f"Invalid sessions: {key}")
            if subset.startswith("formal_reasoning"):
                list(MemoryArenaDataset.reasoning_sessions(row))
            if subset == "group_travel_planner" and not isinstance(row.get("base_person"), dict):
                raise ValueError(f"Missing base person: {key}")
            groups[key] = {"subset": subset, "group_id": key, "record": row}
    return groups


def build_manifest(groups, seed=42):
    splits = {name: [] for name in SPLITS}
    rng = random.Random(seed)
    parent = {key: key for key in groups}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    seen = {}
    for key, group in groups.items():
        row = group["record"]
        identities = ["q:" + " ".join(q.split()) for q in row["questions"]]
        if row.get("paper_name"):
            identities.append("paper:" + row["paper_name"])
        for identity in identities:
            if identity in seen:
                parent[find(key)] = find(seen[identity])
            seen[identity] = key
    components = {}
    for key in groups:
        components.setdefault(find(key), []).append(key)
    for subset in SUBSETS:
        keys = sorted(k for k, members in components.items()
                      if groups[members[0]]["subset"] == subset)
        if len(keys) < 3:
            raise ValueError(f"Need at least three groups in {subset}")
        rng.shuffle(keys)
        n = max(1, round(len(keys) * .15))
        for split, selected in (("validation", keys[:n]), ("test", keys[n:2*n]),
                                ("train", keys[2*n:])):
            splits[split].extend(member for key in selected for member in components[key])
    return {"version": 1, "seed": seed, "dataset": "memoryarena",
            "protocol": "Custom group split of official test; not official leaderboard evaluation",
            "source_sha256": digest(groups), "splits": splits}


def reduce_train_manifest(manifest, groups, train_groups, seed=42):
    """Stratify a smaller train split while keeping duplicate-content groups atomic."""
    original = manifest["splits"]["train"]
    if not 1 <= train_groups <= len(original):
        raise ValueError(f"train_groups must be between 1 and {len(original)}")

    by_subset = {subset: [] for subset in SUBSETS}
    for key in original:
        by_subset[groups[key]["subset"]].append(key)
    exact = {subset: train_groups * len(keys) / len(original)
             for subset, keys in by_subset.items()}
    quotas = {subset: int(value) for subset, value in exact.items()}
    for subset in sorted(SUBSETS, key=lambda name: (exact[name] - quotas[name], name), reverse=True):
        if sum(quotas.values()) == train_groups:
            break
        quotas[subset] += 1

    selected = []
    rng = random.Random(seed)
    for subset in SUBSETS:
        keys = by_subset[subset]
        parent = {key: key for key in keys}

        def find(key):
            while parent[key] != key:
                parent[key] = parent[parent[key]]
                key = parent[key]
            return key

        seen = {}
        for key in keys:
            row = groups[key]["record"]
            identities = ["q:" + " ".join(q.split()) for q in row["questions"]]
            if row.get("paper_name"):
                identities.append("paper:" + row["paper_name"])
            for identity in identities:
                if identity in seen:
                    parent[find(key)] = find(seen[identity])
                seen[identity] = key
        components = {}
        for key in keys:
            components.setdefault(find(key), []).append(key)
        units = list(components.values())
        rng.shuffle(units)
        target = quotas[subset]
        chosen = []
        # Prefer an exact quota; singleton components make this possible here.
        for unit in sorted(units, key=len, reverse=True):
            if len(chosen) + len(unit) <= target:
                chosen.extend(unit)
        if len(chosen) != target:
            raise ValueError(f"Cannot select exactly {target} atomic groups from {subset}")
        selected.extend(chosen)

    selected_set = set(selected)
    reduced = dict(manifest)
    reduced["version"] = 2
    reduced["seed"] = seed
    reduced["protocol"] = manifest["protocol"] + f"; stratified train subset of {train_groups} groups"
    reduced["splits"] = {name: (selected if name == "train" else list(keys))
                         for name, keys in manifest["splits"].items()}
    reduced["excluded_groups"] = (list(manifest.get("excluded_groups", []))
                                  + [key for key in original if key not in selected_set])
    return reduced


def load_manifest(path=MANIFEST, root=RAW):
    groups = read_groups(root)
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("source_sha256") != digest(groups):
        raise ValueError("MemoryArena source changed since split creation")
    if set(manifest.get("splits", {})) != set(SPLITS):
        raise ValueError("Expected train/validation/test splits")
    keys = [key for name in SPLITS for key in manifest["splits"][name]]
    excluded = manifest.get("excluded_groups", [])
    if not excluded and manifest.get("excluded_subsets"):
        active = set(key for split in SPLITS for key in manifest["splits"][split])
        excluded = [key for key in groups if key not in active]
    all_keys = keys + excluded
    if (len(keys) != len(set(keys)) or len(all_keys) != len(set(all_keys))
            or set(all_keys) != set(groups)):
        raise ValueError("Split overlap, missing, or unknown groups")
    # Identical papers/questions must not cross partitions even under different IDs.
    seen = {}
    for split in SPLITS:
        if not manifest["splits"][split] and split != "validation":
            raise ValueError(f"Empty split: {split}")
        for key in manifest["splits"][split]:
            row = groups[key]["record"]
            identities = ["q:" + " ".join(q.split()) for q in row["questions"]]
            if row.get("paper_name"):
                identities.append("paper:" + row["paper_name"])
            for identity in identities:
                if identity in seen and seen[identity] != split:
                    raise ValueError(f"Duplicate content across splits: {key}")
                seen[identity] = split
    return manifest, groups


def session_prompt(group, index):
    row = group["record"]
    background = ""
    if group["subset"].startswith("formal_reasoning"):
        background = row["backgrounds"][index]
    elif group["subset"] == "group_travel_planner":
        background = json.dumps(row["base_person"], ensure_ascii=False)
    return (f"Subset: {group['subset']}\nTask group: {group['group_id']}\n"
            f"Session: {index + 1}\nBackground:\n{background}\n"
            f"Current question:\n{row['questions'][index]}")


def score_tasks(manifest, groups):
    from AgentSelection.data_loader import TaskRecord

    for split in SPLITS:
        for key in manifest["splits"][split]:
            group = groups[key]
            for index in range(len(group["record"]["questions"])):
                yield TaskRecord(f"{key}:{index}", "memoryarena", split,
                                 session_prompt(group, index), None,
                                 {"category": group["subset"]})


def validated_score_splits(rows, manifest, groups, require_complete=True,
                           agent_dataset="memoryarena"):
    from AgentSelection.dataset_config import build_agent_specs

    expected = {t.task_id: t for t in score_tasks(manifest, groups)}
    agents = {a.agent_id: a for a in build_agent_specs(agent_dataset)[1]}
    found = set()
    parts = {s: [] for s in SPLITS}
    for row in rows:
        task = expected.get(row["task_id"])
        agent = agents.get(row["agent_id"])
        if (task is None or agent is None or row["dataset"] != "memoryarena"
                or row["split"] != task.split or row["task_text"] != task.prompt
                or row["agent_description"] != agent.description):
            raise ValueError("Score row does not match current manifest, task, or role pool")
        found.add((task.task_id, agent.agent_id))
        parts[task.split].append(row)
    if require_complete and found != {(task, agent) for task in expected for agent in agents}:
        raise ValueError("Incomplete compatibility scores; finish collection before training")
    return tuple(parts[s] for s in SPLITS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=RAW)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--base-manifest", type=Path, default=MANIFEST)
    parser.add_argument("--train-groups", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.manifest.exists():
        groups = read_groups(args.raw_root)
        if args.train_groups is None:
            manifest = build_manifest(groups, args.seed)
        else:
            base, _ = load_manifest(args.base_manifest, args.raw_root)
            manifest = reduce_train_manifest(base, groups, args.train_groups, args.seed)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("x", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
    manifest, groups = load_manifest(args.manifest, args.raw_root)
    for split, keys in manifest["splits"].items():
        print(split, len(keys), "groups;", sum(len(groups[k]["record"]["questions"]) for k in keys), "sessions")


if __name__ == "__main__":
    main()
