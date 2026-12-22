"""Run the existing MMLU-Pro pipeline with random matched-size teams.

Usage is the same as ExperimentDy.run_mmlupro_agent_selection. Set
ABLATION_SEED to repeat the ablation with another fixed random seed.
"""

import asyncio
import sys
from pathlib import Path

from Ablation.random_matched_selector import RandomMatchedAgentSelector
import ExperimentDy.run_mmlupro_agent_selection as baseline


baseline.MMLUAgentSelector = RandomMatchedAgentSelector


if __name__ == "__main__":
    # Keep the ablation tied to the historical 210-question CSV unless the
    # caller explicitly supplies another frozen CSV.
    if "--subset-csv" not in sys.argv:
        sys.argv.extend([
            "--subset-csv",
            str(Path(__file__).resolve().parents[1] /
                "datasets/MMLU-Pro/test_210_15_per_category_seed42.csv"),
        ])
    if "--split" not in sys.argv:
        sys.argv.extend(["--split", "test"])
    asyncio.run(baseline.main())
