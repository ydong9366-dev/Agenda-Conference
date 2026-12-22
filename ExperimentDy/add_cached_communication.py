"""Collect single-edge gains from cached independent training executions."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from ExperimentDy.ablate_cached_communication import main as replay
from PrePrune.utils.answer_contract import ANSWER_CONTRACT


def select_jobs(cache, limit, seed):
    if limit < 1:
        raise ValueError("Limit must be positive")
    config = cache["config"]
    if config["split"] != "train" or config["memory"] != "none" or config["rounds"] != 1:
        raise ValueError("Expected single-round, memory-free training data")
    candidates = []
    for qid, task in sorted(cache["tasks"].items(), key=lambda item: int(item[0])):
        roles = task["roles"]
        if len(roles) < 2:
            continue
        baseline = task["results"].get("independent")
        if not baseline or "execution" not in baseline:
            raise ValueError(f"Missing independent execution for {qid}")
        candidates.append((int(qid), roles))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    jobs = []
    for qid, roles in candidates[:limit]:
        source, target = rng.sample(roles, 2)
        jobs.append({"question_id": qid, "source": source, "target": target})
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--question-ids", nargs="+", type=int,
                        help="Filter the seeded plan without changing its selected edge directions")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-control", action="store_true",
                        help="Also rerun the same receiver independently and compare equal-call arms")
    args = parser.parse_args()
    raw = args.cache.read_bytes()
    cache = json.loads(raw)
    if cache["config"].get("answer_contract") != ANSWER_CONTRACT:
        raise ValueError("Old prompt contract; collect a new baseline first")
    jobs = select_jobs(cache, args.limit, args.seed)
    if args.question_ids is not None:
        missing = set(args.question_ids) - {job["question_id"] for job in jobs}
        if missing:
            raise ValueError(f"Question IDs outside seeded plan: {sorted(missing)}")
        jobs = [job for job in jobs if job["question_id"] in args.question_ids]
    identity = {"baseline_sha256": hashlib.sha256(raw).hexdigest(),
                "limit": args.limit, "seed": args.seed, "jobs": jobs,
                "retry_control": args.retry_control}
    manifest = args.output_dir / "plan.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != identity:
        raise ValueError("Collection plan changed; choose a new output directory")
    print(json.dumps(identity, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    counts = {-1: 0, 0: 0, 1: 0}
    controlled = {-1: 0, 0: 0, 1: 0}
    comparisons = []
    for job in jobs:
        output = args.output_dir / f"addition_{job['question_id']}.json"
        common = ["--cache", str(args.cache), "--question-id", str(job["question_id"]),
                  "--source-role", job["source"], "--target-role", job["target"]]
        arms = ["add", "retry"] if args.retry_control else ["add"]
        # Alternate execution order without selecting arms by their outcomes.
        if args.retry_control and job["question_id"] % 2:
            arms.reverse()
        retry_output = args.output_dir / f"retry_{job['question_id']}.json"
        for arm in arms:
            path = output if arm == "add" else retry_output
            replay(common + ["--operation", arm, "--output", str(path)])
        result = json.loads(output.read_text(encoding="utf-8"))["result"]
        counts[result["communication_delta"]] += 1
        if args.retry_control:
            control = json.loads(retry_output.read_text(encoding="utf-8"))["result"]
            delta = int(result["added_correct"]) - int(control["added_correct"])
            controlled[delta] += 1
            comparisons.append({"question_id": job["question_id"], "edge": [job["source"], job["target"]],
                                "communication_correct": result["added_correct"],
                                "retry_correct": control["added_correct"], "controlled_delta": delta,
                                "receiver_communication": result["receiver_answer"],
                                "receiver_retry": control["receiver_answer"]})
            print(f"[CONTROLLED] question={job['question_id']} delta={delta} "
                  f"receiver_add={result['receiver_answer']} receiver_retry={control['receiver_answer']}")
    print(f"[SUMMARY] tasks={len(jobs)} gains={counts[1]} harms={counts[-1]} unchanged={counts[0]}")
    if args.retry_control:
        print(f"[CONTROLLED SUMMARY] gains={controlled[1]} harms={controlled[-1]} unchanged={controlled[0]}")
        (args.output_dir / "controlled_summary.json").write_text(
            json.dumps({"counts": controlled, "comparisons": comparisons}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
