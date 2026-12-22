"""Train the rebuttal MLP with the completed, fixed data partitions."""

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from AgentSelection.score_mlp.dataset import load_score_rows
from AgentSelection.score_mlp.train import train_model


DATA_DIR = (
    Path(__file__).resolve().parent
    / "04_mlp_without_gsm8k_test_overlap"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "models"
    / "agent_selection"
    / "score_mlp_3way_gsm8k_no_overlap_replenished"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()

    partitions = tuple(
        load_score_rows(DATA_DIR / f"{name}.jsonl")
        for name in ("train", "validation", "test")
    )
    expected = (5202, 1109, 1109)
    actual = tuple(len(rows) for rows in partitions)
    if actual != expected:
        raise ValueError(f"Fixed partition sizes are {actual}, expected {expected}")

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {output_dir}. Choose a new --output-dir."
        )

    train_model(
        input_path=DATA_DIR / "all.jsonl",
        output_dir=output_dir,
        validation_ratio=0.15,
        test_ratio=0.15,
        seed=42,
        epochs=80,
        batch_size=64,
        learning_rate=1e-3,
        patience=12,
        device_name=args.device,
        predefined_rows=partitions,
    )


if __name__ == "__main__":
    main()
