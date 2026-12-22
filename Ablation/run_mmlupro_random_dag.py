"""A6: original roles and VGAE edge count, with random DAG connections."""

import argparse
import asyncio
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ablation-seed", type=int, default=42)
    args, remaining = parser.parse_known_args()
    from Ablation.random_dag_graph import RandomMatchedDAGGraph
    import ExperimentDy.run_mmlupro_agent_selection as baseline

    original_parse = baseline.parse_args

    def parse_args():
        config = original_parse()
        if not config.optimized_spatial or not config.load_model:
            raise ValueError("A6 requires --optimized-spatial and --load-model")
        if config.num_rounds != 1 or config.optimized_temporal:
            raise ValueError("A6 supports one spatial round without temporal edges")
        return config

    sys.argv = [sys.argv[0], *remaining]
    defaults = {
        "--subset-csv": str(Path(__file__).resolve().parents[1] /
                            "datasets/MMLU-Pro/test_210_15_per_category_seed42.csv"),
        "--split": "test",
        "--limit-questions": "210",
    }
    for flag, value in defaults.items():
        if not any(arg == flag or arg.startswith(flag + "=") for arg in remaining):
            sys.argv.extend([flag, value])
    RandomMatchedDAGGraph.ablation_seed = args.ablation_seed
    baseline.Graph = RandomMatchedDAGGraph
    baseline.parse_args = parse_args
    asyncio.run(baseline.main())


if __name__ == "__main__":
    main()
