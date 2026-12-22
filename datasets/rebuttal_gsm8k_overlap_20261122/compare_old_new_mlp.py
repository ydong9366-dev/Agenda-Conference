"""Compare old and decontaminated MLP predictions on fixed GSM8K tasks."""

import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from AgentSelection.coverage import CapabilityCoverageModel
from AgentSelection.dataset_config import build_agent_specs
from AgentSelection.score_mlp.predict import CompatibilityScorePredictor
from AgentSelection.selector import greedy_marginal_select


ROOT = Path(__file__).resolve().parent
OLD_MODEL = PROJECT_ROOT / "models/agent_selection/score_mlp_3way"
NEW_MODEL = (
    PROJECT_ROOT
    / "models/agent_selection/score_mlp_3way_gsm8k_no_overlap_replenished"
)
CAPABILITY_MODEL = PROJECT_ROOT / "models/agent_selection/capability_gsm8k.pkl"
OUTPUT_DIR = ROOT / "comparison_old_vs_replenished_mlp"


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def predict_all(model_dir: Path, tasks: list[str], descriptions: list[str]) -> np.ndarray:
    predictor = CompatibilityScorePredictor(model_dir, "cpu")
    task_embeddings = predictor.preprocessor.encode(tasks)
    agent_embeddings = predictor.preprocessor.encode(descriptions)
    task_norms = np.linalg.norm(task_embeddings, axis=1, keepdims=True)
    agent_norms = np.linalg.norm(agent_embeddings, axis=1, keepdims=True).T
    cosine = task_embeddings @ agent_embeddings.T / (task_norms * agent_norms + 1e-12)
    cosine = np.clip((1.0 + cosine) / 2.0, 0.0, 1.0)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(tasks), 128):
            task_batch = task_embeddings[start : start + 128]
            cosine_batch = cosine[start : start + 128]
            repeated_tasks = np.repeat(task_batch, len(descriptions), axis=0)
            tiled_agents = np.tile(agent_embeddings, (len(task_batch), 1))
            features = np.concatenate(
                [
                    repeated_tasks,
                    tiled_agents,
                    repeated_tasks * tiled_agents,
                    np.abs(repeated_tasks - tiled_agents),
                    cosine_batch.reshape(-1, 1),
                ],
                axis=1,
            ).astype(np.float32)
            output = predictor.model(torch.from_numpy(features).to(predictor.device))
            predictions.append(output.cpu().numpy().reshape(len(task_batch), len(descriptions)))
    result = np.concatenate(predictions, axis=0)
    del predictor
    gc.collect()
    return result


def select_agents(scores, agent_records, coverage_model):
    score_map = {
        record["agent_id"]: float(score)
        for record, score in zip(agent_records, scores)
    }
    weights, coverages = coverage_model.from_agent_scores(score_map)
    candidates = []
    for record, score, coverage in zip(agent_records, scores, coverages):
        candidate = dict(record)
        candidate["compatibility_score"] = float(score)
        candidate["capability_coverage"] = coverage.tolist()
        candidates.append(candidate)
    selected = greedy_marginal_select(
        candidates,
        max_agents=4,
        min_gain=0.03,
        f2_weight=0.5,
        capability_weights=weights,
    )
    return [item["agent_id"] for item in selected]


def summarize(name, old, new, details):
    delta = new - old
    absolute = np.abs(delta)
    task_mae = absolute.mean(axis=1)
    old_rank = np.argsort(-old, axis=1, kind="stable")
    new_rank = np.argsort(-new, axis=1, kind="stable")
    exact_rank = np.all(old_rank == new_rank, axis=1)
    top1 = old_rank[:, 0] == new_rank[:, 0]
    top2 = np.asarray(
        [set(a[:2]) == set(b[:2]) for a, b in zip(old_rank, new_rank)]
    )
    selected_exact = np.asarray(
        [set(row["old_selected"]) == set(row["new_selected"]) for row in details]
    )
    selected_order = np.asarray(
        [row["old_selected"] == row["new_selected"] for row in details]
    )
    return {
        "name": name,
        "tasks": len(old),
        "score_mae": float(absolute.mean()),
        "score_rmse": float(np.sqrt(np.mean(delta**2))),
        "score_mean_signed_change": float(delta.mean()),
        "score_max_absolute_change": float(absolute.max()),
        "score_pearson": float(np.corrcoef(old.ravel(), new.ravel())[0, 1]),
        "task_score_mae_median": float(np.median(task_mae)),
        "task_score_mae_p90": float(np.quantile(task_mae, 0.90)),
        "top1_agreement": float(top1.mean()),
        "top2_set_agreement": float(top2.mean()),
        "full_ranking_agreement": float(exact_rank.mean()),
        "selected_set_agreement": float(selected_exact.mean()),
        "selected_order_agreement": float(selected_order.mean()),
        "old_mean_selected_agents": float(
            np.mean([len(row["old_selected"]) for row in details])
        ),
        "new_mean_selected_agents": float(
            np.mean([len(row["new_selected"]) for row in details])
        ),
        "changed_top1_tasks": int((~top1).sum()),
        "changed_selected_set_tasks": int((~selected_exact).sum()),
    }


def main():
    assert OLD_MODEL.exists() and NEW_MODEL.exists() and CAPABILITY_MODEL.exists()
    assert not OUTPUT_DIR.exists()
    train_rows = read_jsonl(ROOT / "02_gsm8k_topology_train/train.jsonl")
    test_rows = read_jsonl(ROOT / "03_gsm8k_topology_test/test.jsonl")
    combined = [
        {"group": "topology_train", "task_id": index, **row}
        for index, row in enumerate(train_rows)
    ] + [
        {"group": "topology_test", "task_id": index, **row}
        for index, row in enumerate(test_rows)
    ]
    tasks = [row["question"] for row in combined]
    _, specs = build_agent_specs("gsm8k")
    agent_records = [
        {
            "agent_id": agent.agent_id,
            "agent_name": agent.name,
            "agent_description": agent.description,
            "cost": 1.0,
        }
        for agent in specs
    ]
    descriptions = [row["agent_description"] for row in agent_records]
    old_scores = predict_all(OLD_MODEL, tasks, descriptions)
    new_scores = predict_all(NEW_MODEL, tasks, descriptions)
    assert old_scores.shape == new_scores.shape == (800, 4)
    coverage_model = CapabilityCoverageModel.load(CAPABILITY_MODEL)
    details = []
    for row, old, new in zip(combined, old_scores, new_scores):
        old_rank = np.argsort(-old, kind="stable")
        new_rank = np.argsort(-new, kind="stable")
        details.append(
            {
                "group": row["group"],
                "task_id": row["task_id"],
                "question": row["question"],
                "old_scores": {
                    item["agent_name"]: float(score)
                    for item, score in zip(agent_records, old)
                },
                "new_scores": {
                    item["agent_name"]: float(score)
                    for item, score in zip(agent_records, new)
                },
                "old_ranking": [agent_records[index]["agent_name"] for index in old_rank],
                "new_ranking": [agent_records[index]["agent_name"] for index in new_rank],
                "old_selected": select_agents(old, agent_records, coverage_model),
                "new_selected": select_agents(new, agent_records, coverage_model),
            }
        )
    train_details = details[:300]
    test_details = details[300:]
    report = {
        "old_model": str(OLD_MODEL),
        "new_model": str(NEW_MODEL),
        "selection_settings": {
            "max_agents": 4,
            "f2_weight": 0.5,
            "min_gain": 0.03,
            "capability_model": str(CAPABILITY_MODEL),
        },
        "topology_train": summarize(
            "topology_train", old_scores[:300], new_scores[:300], train_details
        ),
        "topology_test": summarize(
            "topology_test", old_scores[300:], new_scores[300:], test_details
        ),
    }
    old_summary = json.loads((OLD_MODEL / "training_summary.json").read_text(encoding="utf-8"))
    new_summary = json.loads((NEW_MODEL / "training_summary.json").read_text(encoding="utf-8"))
    report["mlp_held_out_metrics"] = {
        "old": old_summary["test_metrics"],
        "new": new_summary["test_metrics"],
    }
    OUTPUT_DIR.mkdir()
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (OUTPUT_DIR / "per_task.jsonl").open("x", encoding="utf-8") as file:
        for row in details:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
