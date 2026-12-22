"""Compare probability and ranking baselines on the same task-level split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from AgentSelection.mlp.dataset import (
    EmbeddingPreprocessor,
    build_features,
    load_successful_rows,
    split_rows_by_task,
)
from AgentSelection.mlp.evaluate import classification_metrics, ranking_metrics
from AgentSelection.mlp.model import SuccessProbabilityMLP, resolve_device


def evaluate_method(
    rows: list[dict],
    probabilities: np.ndarray,
) -> dict[str, float | None]:
    labels = np.asarray([int(row["agent_correct"]) for row in rows])
    task_keys = [
        f"{row['dataset']}:{row['split']}:{row['task_id']}" for row in rows
    ]
    return {
        **classification_metrics(labels, probabilities),
        **ranking_metrics(task_keys, labels, probabilities),
    }


def load_mlp_probabilities(
    rows: list[dict],
    model_dir: str | Path,
    device_name: str,
) -> np.ndarray:
    model_path = Path(model_dir)
    device = resolve_device(device_name)
    preprocessor = EmbeddingPreprocessor.load(model_path / "preprocessor.pkl")
    features, _ = build_features(rows, preprocessor)
    checkpoint = torch.load(model_path / "model.pt", map_location=device, weights_only=False)
    model = SuccessProbabilityMLP(input_dim=checkpoint["input_dim"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(features).to(device))).cpu().numpy()


def compare_methods(
    input_path: str | Path,
    model_dir: str | Path,
    validation_ratio: float = 0.2,
    seed: int = 42,
    device_name: str = "cpu",
) -> dict[str, object]:
    rows = load_successful_rows(input_path)
    train_rows, validation_rows = split_rows_by_task(rows, validation_ratio, seed)
    train_labels = np.asarray([int(row["agent_correct"]) for row in train_rows])
    validation_labels = np.asarray([int(row["agent_correct"]) for row in validation_rows])

    # 固定概率使用训练集正样本比例，避免使用验证集标签造成数据泄漏。
    constant_probability = float(np.mean(train_labels))
    methods = {
        "constant_train_rate": np.full(len(validation_rows), constant_probability),
        "agent_score": np.asarray(
            [float(row["agent_score"]) for row in validation_rows], dtype=np.float32
        ),
        "mlp": load_mlp_probabilities(validation_rows, model_dir, device_name),
    }
    result = {
        "input": str(input_path),
        "model_dir": str(model_dir),
        "validation_tasks": len({row["task_id"] for row in validation_rows}),
        "validation_rows": len(validation_rows),
        "train_positive_rate": constant_probability,
        "methods": {
            name: evaluate_method(validation_rows, probabilities)
            for name, probabilities in methods.items()
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare MLP and agent-score baselines.")
    parser.add_argument("--input", required=True, help="清洗后的 JSONL 数据")
    parser.add_argument("--model-dir", required=True, help="已训练 MLP 目录")
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = parser.parse_args()
    compare_methods(
        input_path=args.input,
        model_dir=args.model_dir,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
