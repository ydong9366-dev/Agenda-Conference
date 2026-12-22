"""Audit answer disagreements and existing controlled experiments offline."""

import argparse
import hashlib
import json
from pathlib import Path

from PrePrune.utils.answer_contract import ANSWER_CONTRACT, parse_final_answer


def disagreement_edges(answers):
    if any(not value for value in answers.values()):
        raise ValueError("Invalid agent answer")
    return [(source, target) for source in answers for target in answers
            if source != target and answers[source] != answers[target]]


def audit(cache_paths, result_dirs):
    experiments = {}
    for directory in result_dirs:
        for path in sorted(directory.glob("addition_*.json")):
            added = json.loads(path.read_text(encoding="utf-8"))
            config = added["config"]
            retry_path = directory / f"retry_{config['question_id']}.json"
            if not retry_path.exists() or "result" not in added:
                continue
            retry = json.loads(retry_path.read_text(encoding="utf-8"))
            expected = dict(config, operation="retry")
            if retry["config"] != expected or "result" not in retry:
                raise ValueError(f"Invalid paired control: {path}")
            a, r = added["result"], retry["result"]
            if a["correct_answer"] != r["correct_answer"]:
                raise ValueError(f"Conflicting targets: {path}")
            delta = int(a["added_answer"] == a["correct_answer"]) - int(r["added_answer"] == r["correct_answer"])
            key = (config["baseline_sha256"], str(config["question_id"]), *config["added_edge"])
            experiments.setdefault(key, []).append({"delta": delta, "path": str(path.resolve())})
    tasks, seen = [], set()
    for cache_path in cache_paths:
        raw = cache_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        cache = json.loads(raw)
        config = cache["config"]
        if (config.get("answer_contract") != ANSWER_CONTRACT or config["split"] != "train"
                or config["memory"] != "none" or config["rounds"] != 1):
            raise ValueError(f"Unsupported cache: {cache_path}")
        for qid, task in sorted(cache["tasks"].items(), key=lambda item: int(item[0])):
            identity = (digest, qid)
            if identity in seen:
                continue
            seen.add(identity)
            baseline = task["results"]["independent"]
            agents = baseline["execution"]["agents"]
            if baseline["executed_edges"] or set(task["roles"]) != {n["role"] for n in agents}:
                raise ValueError(f"Invalid independent baseline for {qid}")
            answers = {n["role"]: parse_final_answer(n["outputs"][0]) for n in agents}
            candidates = []
            for source, target in disagreement_edges(answers):
                candidates.append({"source": source, "target": target,
                                   "observations": experiments.get((digest, qid, source, target), [])})
            tasks.append({"cache": str(cache_path.resolve()), "baseline_sha256": digest,
                          "question_id": int(qid), "category": task["category"],
                          "answers": answers, "correct_answer": baseline["correct_answer"],
                          "baseline_answer": baseline["answer"], "candidates": candidates})
    return {"tasks": tasks, "summary": {
        "tasks": len(tasks), "multi_agent_tasks": sum(len(t["answers"]) > 1 for t in tasks),
        "disagreement_tasks": sum(bool(t["candidates"]) for t in tasks),
        "directed_candidates": sum(len(t["candidates"]) for t in tasks),
        "untested_candidates": sum(not e["observations"] for t in tasks for e in t["candidates"])}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caches", required=True, nargs="+", type=Path)
    parser.add_argument("--result-dirs", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new output path; previous reports are preserved")
    report = audit(args.caches, args.result_dirs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"]))
    for task in report["tasks"]:
        if task["candidates"]:
            print(f"[DISAGREEMENT] id={task['question_id']} answers={task['answers']}")
            for edge in task["candidates"]:
                print(f"  {edge['source']} -> {edge['target']}: "
                      f"deltas={[r['delta'] for r in edge['observations']]}")


if __name__ == "__main__":
    main()
