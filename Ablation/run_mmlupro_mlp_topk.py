"""Run MMLU-Pro with same-size teams chosen by MLP score only."""

import asyncio
import sys
from pathlib import Path

from Ablation.random_matched_selector import MLPTopKMatchedAgentSelector
import ExperimentDy.run_mmlupro_agent_selection as baseline


baseline.MMLUAgentSelector = MLPTopKMatchedAgentSelector


if __name__ == "__main__":
    if "--subset-csv" not in sys.argv:
        sys.argv.extend([
            "--subset-csv",
            str(Path(__file__).resolve().parents[1] /
                "datasets/MMLU-Pro/test_210_15_per_category_seed42.csv"),
        ])
    if "--split" not in sys.argv:
        sys.argv.extend(["--split", "test"])
    asyncio.run(baseline.main())
