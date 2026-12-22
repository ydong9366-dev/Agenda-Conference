"""Train an MLP to approximate the hybrid task-agent compatibility score."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from AgentSelection.score_mlp.dataset import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingPreprocessor,
    build_features,
    load_score_rows,
    split_rows_by_task,
)
from AgentSelection.score_mlp.evaluate import ranking_metrics, regression_metrics
from AgentSelection.score_mlp.model import CompatibilityScoreMLP, resolve_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(
    input_path: str | Path,
    output_dir: str | Path,
    embedding_model: str | Path = DEFAULT_EMBEDDING_MODEL,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    epochs: int = 80,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    patience: int = 12,
    device_name: str | None = None,
    predefined_rows: tuple | None = None,
) -> dict[str, object]:
    set_seed(seed)
    rows = load_score_rows(input_path)
    if len(rows) < 2:
        raise ValueError("At least two valid score records are required")
    train_rows, validation_rows, test_rows = (
        predefined_rows if predefined_rows is not None else
        split_rows_by_task(rows, validation_ratio, test_ratio, seed)
    )
    if not train_rows or not validation_rows or not test_rows:
        raise ValueError("Train, validation, and test sets must contain records")

    train_texts = [str(row["task_text"]) for row in train_rows] + [
        str(row["agent_description"]) for row in train_rows
    ]
    preprocessor = EmbeddingPreprocessor.fit(train_texts, embedding_model)
    train_features, train_targets = build_features(train_rows, preprocessor)
    validation_features, validation_targets = build_features(validation_rows, preprocessor)
    test_features, test_targets = build_features(test_rows, preprocessor)

    device = resolve_device(device_name)
    model = CompatibilityScoreMLP(input_dim=train_features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss()
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_features), torch.from_numpy(train_targets)),
        batch_size=batch_size,
        shuffle=True,
    )
    validation_inputs = torch.from_numpy(validation_features).to(device)
    validation_targets_tensor = torch.from_numpy(validation_targets).to(device)
    test_inputs = torch.from_numpy(test_features).to(device)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0
        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(features), targets)
            loss.backward()
            optimizer.step()
            train_loss_total += loss.item() * len(targets)

        model.eval()
        with torch.no_grad():
            validation_predictions = model(validation_inputs)
            validation_loss = criterion(
                validation_predictions, validation_targets_tensor
            ).item()
        train_loss = train_loss_total / len(train_rows)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
        )
        print(
            f"Epoch {epoch:03d}: train_loss={train_loss:.6f}, "
            f"validation_loss={validation_loss:.6f}"
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": train_features.shape[1],
                    "embedding_dim": 384,
                    "target": "hybrid_score",
                    "best_epoch": best_epoch,
                },
                output_path / "model.pt",
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    preprocessor.save(output_path / "preprocessor.pkl")
    checkpoint = torch.load(output_path / "model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        validation_predictions = model(validation_inputs).cpu().numpy()
        test_predictions = model(test_inputs).cpu().numpy()

    validation_task_keys = [
        f"{row['dataset']}:{row['split']}:{row['task_id']}" for row in validation_rows
    ]
    test_task_keys = [
        f"{row['dataset']}:{row['split']}:{row['task_id']}" for row in test_rows
    ]
    validation_metrics = regression_metrics(validation_targets, validation_predictions)
    validation_metrics.update(
        ranking_metrics(validation_task_keys, validation_targets, validation_predictions)
    )
    test_metrics = regression_metrics(test_targets, test_predictions)
    test_metrics.update(ranking_metrics(test_task_keys, test_targets, test_predictions))
    summary = {
        "split_strategy": "predefined" if predefined_rows is not None else "random_by_task",
        "input": str(input_path),
        "output_dir": str(output_path),
        "embedding_backend": preprocessor.backend,
        "device": str(device),
        "target": "hybrid_score",
        "feature_description": "task_embedding + agent_embedding + product + absolute_difference + cosine_score",
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "test_rows": len(test_rows),
        "train_tasks": len({(row["dataset"], row["split"], row["task_id"]) for row in train_rows}),
        "validation_tasks": len({(row["dataset"], row["split"], row["task_id"]) for row in validation_rows}),
        "test_tasks": len({(row["dataset"], row["split"], row["task_id"]) for row in test_rows}),
        "best_epoch": best_epoch,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    (output_path / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train compatibility-score regression MLP.")
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--output-dir", default="models/agent_selection/score_mlp_all"
    )
    parser.add_argument("--embedding-model", default=str(DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    train_model(
        input_path=args.input,
        output_dir=args.output_dir,
        embedding_model=args.embedding_model,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
