"""Collect the authorized replacement labels, with resumable response records."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
import numpy as np
from openai import OpenAI

from ExperimentDy.LLM_score import LLMScorer


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_scores(content, count):
    data = json.loads(content)
    scores = data["scores"]
    if len(scores) != count or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or not 0 <= value <= 1 for value in scores
    ):
        raise ValueError("Invalid score count or range")
    return [float(value) for value in scores]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    plan = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
    tasks = read_jsonl(HERE / "tasks.jsonl")
    agents = plan["agents"]
    model = plan["scorer_model"][0]
    assert len(tasks) == 176 and len(agents) == 4 and plan["llm_weight"] == 0.5
    descriptions = [agent["agent_description"] for agent in agents]
    tasks_by_id = {task["task_id"]: task for task in tasks}
    assert len(tasks_by_id) == len(tasks)
    responses_path = HERE / "score_responses.jsonl"
    completed = {}
    for row in read_jsonl(responses_path):
        task = tasks_by_id[row["task_id"]]
        prompt = LLMScorer._build_batch_prompt(task["task_text"], descriptions)
        assert row["requested_model"] == model
        assert row["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
        assert row["scores"] == parse_scores(row["content"], len(agents))
        assert task["task_id"] not in completed
        completed[task["task_id"]] = row

    load_dotenv(ROOT / "template.env", override=False)
    if not os.getenv("DEEPSEEK_API_KEY"):
        raise RuntimeError("Scoring API credential is unavailable")
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                    base_url=os.getenv("DEEPSEEK_BASE_URL"), timeout=180, max_retries=0)

    def request(task):
        prompt = LLMScorer._build_batch_prompt(task["task_text"], descriptions)
        for attempt in range(3):
            try:
                result = client.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"}, temperature=0,
                )
                content = result.choices[0].message.content
                scores = parse_scores(content, len(agents))
                return {"task_id": task["task_id"], "requested_model": model,
                        "response_model": result.model, "response_id": result.id,
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        "content": content, "scores": scores,
                        "usage": result.usage.model_dump() if result.usage else None,
                        "collected_at": datetime.now(timezone.utc).isoformat()}
            except Exception as error:
                status = getattr(error, "status_code", None)
                print(f"request_error task={task['task_id']} type={type(error).__name__} status={status}", flush=True)
                if status in (400, 401, 403, 404) or attempt == 2:
                    raise RuntimeError(f"Scoring stopped: {type(error).__name__}, status={status}") from None
                time.sleep(2 * (attempt + 1))

    pending = [task for task in tasks if task["task_id"] not in completed]
    if args.limit is not None:
        pending = pending[:args.limit]
    print(f"model={model} completed={len(completed)} pending_this_run={len(pending)}", flush=True)
    with responses_path.open("a", encoding="utf-8") as output, ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(pending), 4):
            futures = [pool.submit(request, task) for task in pending[start:start + 4]]
            failures = []
            for future in futures:
                try:
                    row = future.result()
                except RuntimeError as error:
                    failures.append(str(error))
                    continue
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                completed[row["task_id"]] = row
                print(f"scored={len(completed)}/{len(tasks)}", flush=True)
            if failures:
                raise RuntimeError("; ".join(failures))
    client.close()
    if len(completed) != len(tasks):
        return

    from AgentSelection.task_agent_scorer import TaskAgentScorer
    from AgentSelection.agent_runner import AgentSpec
    from AgentSelection.data_loader import TaskRecord

    scorer = TaskAgentScorer(model=model, llm_weight=plan["llm_weight"])
    if scorer.embedding_model is None:
        raise RuntimeError("Original MiniLM embedding model is unavailable")
    specs = [AgentSpec(a["agent_id"], a["agent_name"], a["agent_description"]) for a in agents]
    rows = []
    for task in tasks:
        response = completed[task["task_id"]]
        scorer.scorer.get_batch_scores = lambda prompt, descs, values=response["scores"]: values
        record = TaskRecord(task["task_id"], "gsm8k", task["split"], task["task_text"], task["reference_answer"])
        details = scorer.score_details(record, specs)
        for agent in agents:
            scores = details[agent["agent_id"]]
            assert abs(scores["hybrid_score"] - 0.5 * (scores["cosine_score"] + scores["llm_score"])) < 1e-12
            rows.append({"task_id": task["task_id"], "dataset": "gsm8k", "split": task["split"],
                         "task_text": task["task_text"], "reference_answer": task["reference_answer"],
                         "task_category": None, **agent, **scores, "agent_score": scores["hybrid_score"],
                         "llm_weight": plan["llm_weight"], "scorer_model": model,
                         "collected_at": response["collected_at"], "mlp_partition": task["mlp_partition"]})
    assert len(rows) == len({(r["task_id"], r["agent_id"]) for r in rows}) == 704
    destination = HERE / "compatibility_scores.jsonl"
    temporary = HERE / "compatibility_scores.pending"
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    assert read_jsonl(temporary) == rows
    temporary.replace(destination)
    plan.update(status="scoring_complete", labels="704 validated hybrid-score records in compatibility_scores.jsonl",
                scored_tasks=len(completed), scored_records=len(rows),
                response_models=sorted({r["response_model"] for r in completed.values()}),
                scores_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    (HERE / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"COMPLETE tasks={len(completed)} records={len(rows)} output={destination}", flush=True)


if __name__ == "__main__":
    main()
