"""Collect and train MemoryArena compatibility MLP and coverage model."""

import argparse
import json
import os
import random
from pathlib import Path

from ExperimentDy.memoryarena_data import (
    ROOT, RAW, MANIFEST, digest, load_manifest, score_tasks, validated_score_splits,
)


def internal_group_validation(train_rows, seed=42, validation_fraction=0.15):
    """Create MLP-only validation rows without adding a manifest split."""
    groups = {}
    for row in train_rows:
        group_id = str(row["task_id"]).rsplit(":", 1)[0]
        groups.setdefault(group_id, []).append(row)
    if len(groups) < 2:
        raise ValueError("At least two training groups are required for internal validation")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    validation_ids = set(keys[:max(1, round(len(keys) * validation_fraction))])
    validation = [row for key in keys if key in validation_ids for row in groups[key]]
    training = [row for key in keys if key not in validation_ids for row in groups[key]]
    return training, validation, sorted(validation_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "train"])
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw-root", type=Path, default=RAW)
    parser.add_argument("--scores", type=Path, default=ROOT / "result/agent_selection/memoryarena_scores.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models/agent_selection/memoryarena")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--agent-dataset", choices=["memoryarena", "memoryarena_mathphys"],
                        default="memoryarena")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    manifest, groups = load_manifest(args.manifest, args.raw_root)
    from AgentSelection.dataset_config import build_agent_specs
    _, agents = build_agent_specs(args.agent_dataset)
    if args.stage == "collect":
        from AgentSelection.score_mlp.dataset import load_score_rows
        if args.scores.exists():
            validated_score_splits(load_score_rows(args.scores), manifest, groups,
                                   require_complete=False, agent_dataset=args.agent_dataset)
        from dotenv import load_dotenv
        from AgentSelection.model_config import BASE_MODEL
        from AgentSelection.score_collector import collect_score_data
        from AgentSelection.task_agent_scorer import TaskAgentScorer
        load_dotenv(ROOT / "template.env", override=False)
        scorer = TaskAgentScorer(api_key=os.getenv("DEEPSEEK_API_KEY"),
                                 base_url=os.getenv("DEEPSEEK_BASE_URL"), model=BASE_MODEL)
        collect_score_data(score_tasks(manifest, groups), agents, scorer, args.scores)
    else:
        if args.epochs < 1:
            raise ValueError("epochs must be positive")
        from AgentSelection.score_mlp.dataset import load_score_rows
        from AgentSelection.score_mlp.train import train_model
        from AgentSelection.coverage import CapabilityCoverageModel
        if (args.output_dir / "model.pt").exists():
            raise FileExistsError("Selection model exists; choose a new output directory")
        rows = load_score_rows(args.scores)
        parts = validated_score_splits(rows, manifest, groups,
                                       agent_dataset=args.agent_dataset)
        validation_note = "manifest validation"
        if not parts[1]:
            internal_train, internal_validation, internal_ids = internal_group_validation(
                parts[0], seed=manifest["seed"])
            parts = (internal_train, internal_validation, parts[2])
            validation_note = f"internal training groups: {internal_ids}"
        train_model(args.scores, args.output_dir, epochs=args.epochs,
                    device_name=args.device, predefined_rows=parts)
        coverage = CapabilityCoverageModel.fit_from_score_rows(
            parts[0], [a.agent_id for a in agents], seed=manifest["seed"], max_clusters=8)
        coverage.save(args.output_dir / "capability_memoryarena.pkl")
        (args.output_dir / "memoryarena_provenance.json").write_text(json.dumps({
            "manifest_hash": digest(manifest), "roles_hash": digest([a.__dict__ for a in agents]),
            "scores_sha256": digest(rows), "protocol": manifest["protocol"],
            "mlp_validation": validation_note,
        }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
