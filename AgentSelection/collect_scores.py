"""CLI for collecting compatibility scores across all supported datasets."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / "template.env", override=False)

from AgentSelection.dataset_config import build_agent_specs
from AgentSelection.data_loader import TaskRecord, load_tasks
from AgentSelection.model_config import BASE_MODEL
from AgentSelection.score_collector import collect_score_data
from AgentSelection.task_agent_scorer import TaskAgentScorer


@dataclass(frozen=True)
class DatasetJob:
    name: str
    input_path: Path
    split: str
    limit: int | None = None
    per_category: int | None = None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect task-agent compatibility scores without answer generation."
    )
    parser.add_argument(
        "--output",
        default="result/agent_selection/compatibility_scores.jsonl",
        help="统一输出 JSONL 文件",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["mmlu", "mmlupro", "gsm8k", "humaneval"],
        default=["mmlu", "mmlupro", "gsm8k", "humaneval"],
        help="要采集的数据集，默认全部支持的数据集",
    )
    parser.add_argument("--mmlu-input", default="datasets/MMLU/data/dev")
    parser.add_argument("--mmlu-split", default="dev")
    parser.add_argument("--mmlu-limit", type=int, default=285)
    parser.add_argument("--mmlupro-input", default="datasets/MMLU-Pro/validation.csv")
    parser.add_argument("--mmlupro-split", default="validation")
    parser.add_argument(
        "--mmlupro-per-category",
        type=int,
        default=5,
        help="MMLU-Pro 每个学科采样数量，当前 validation 每类最多 5 条",
    )
    parser.add_argument("--gsm8k-input", default="datasets/gsm8k/gsm8k.jsonl")
    parser.add_argument("--gsm8k-split", default="train")
    parser.add_argument("--gsm8k-limit", type=int, default=500)
    parser.add_argument("--humaneval-input", default="datasets/humaneval/humaneval-py.jsonl")
    parser.add_argument("--humaneval-split", default="test")
    parser.add_argument("--humaneval-limit", type=int, default=161)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-weight", type=float, default=0.5)
    parser.add_argument("--api-timeout", type=float, default=180.0)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    jobs = _build_jobs(args)
    api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY")
    base_url = args.base_url or os.getenv("DEEPSEEK_BASE_URL")
    scorer = TaskAgentScorer(
        api_key=api_key,
        base_url=base_url,
        model=BASE_MODEL,
        timeout=args.api_timeout,
        llm_weight=args.llm_weight,
    )

    total = 0
    for job in jobs:
        tasks = load_tasks(
            job.input_path,
            job.name,
            job.split,
            limit=job.limit,
            seed=args.seed,
            per_category=job.per_category,
        )
        _, agents = build_agent_specs(job.name)
        print(
            f"[{job.name}] tasks={len(tasks)}, agents={len(agents)}, "
            f"records={len(tasks) * len(agents)}"
        )
        total += collect_score_data(
            tasks=tasks,
            agents=agents,
            scorer=scorer,
            output_path=args.output,
            resume=not args.no_resume,
        )
    print(f"Collected {total} new compatibility-score records.")


def _build_jobs(args: argparse.Namespace) -> list[DatasetJob]:
    all_jobs = {
        "mmlu": DatasetJob(
            "mmlu", Path(args.mmlu_input), args.mmlu_split, limit=args.mmlu_limit
        ),
        "mmlupro": DatasetJob(
            "mmlupro",
            Path(args.mmlupro_input),
            args.mmlupro_split,
            per_category=args.mmlupro_per_category,
        ),
        "gsm8k": DatasetJob(
            "gsm8k", Path(args.gsm8k_input), args.gsm8k_split, limit=args.gsm8k_limit
        ),
        "humaneval": DatasetJob(
            "humaneval",
            Path(args.humaneval_input),
            args.humaneval_split,
            limit=args.humaneval_limit,
        ),
    }
    return [all_jobs[name] for name in args.datasets]


if __name__ == "__main__":
    main()
