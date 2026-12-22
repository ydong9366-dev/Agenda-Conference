"""Command-line entry point for collecting task-agent behavior data."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / "template.env", override=False)

from AgentSelection.agent_runner import AgentRunner
from AgentSelection.collector import collect_behavior_data
from AgentSelection.data_loader import load_tasks
from AgentSelection.dataset_config import build_agent_specs, normalize_dataset_name
from AgentSelection.score_table import load_prior_scores
from AgentSelection.task_agent_scorer import TaskAgentScorer
from AgentSelection.model_config import BASE_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect task-agent behavior data.")
    parser.add_argument("--input", required=True, help="CSV/JSONL file or dataset directory")
    parser.add_argument("--dataset", required=True, help="Dataset name, e.g. mmlu or gsm8k")
    parser.add_argument("--split", default="unknown")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--prompt-set", default=None, help="Prompt set; defaults to dataset name")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--limit", type=int, default=None)
    sampling.add_argument(
        "--per-category",
        type=int,
        default=None,
        help="按 category/subject 每类采样指定数量，适合 MMLU-Pro 分层采样",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--api-timeout",
        type=float,
        default=180.0,
        help="单次回答或评分 API 请求的超时时间（秒）",
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--prior-data",
        action="append",
        default=[],
        help="已有采集结果 JSONL，可重复指定，用于计算 agent_score",
    )
    parser.add_argument("--prior-mean", type=float, default=0.5)
    parser.add_argument("--prior-strength", type=float, default=2.0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY")
    base_url = args.base_url or os.getenv("DEEPSEEK_BASE_URL")

    dataset_name = normalize_dataset_name(args.dataset)
    prompt_set_name = args.prompt_set or dataset_name
    prior_scores = (
        load_prior_scores(
            args.prior_data,
            prior_mean=args.prior_mean,
            prior_strength=args.prior_strength,
        )
        if args.prior_data
        else {}
    )
    prompt_set, agents = build_agent_specs(
        dataset_name,
        prior_scores=prior_scores,
        prompt_set_name=prompt_set_name,
    )
    tasks = load_tasks(
        args.input,
        dataset_name,
        args.split,
        limit=args.limit,
        seed=args.seed,
        per_category=args.per_category,
    )
    print(BASE_MODEL)
    runner = AgentRunner(
        prompt_set=prompt_set,
        api_key=api_key,
        base_url=base_url,
        model=BASE_MODEL,
        temperature=args.temperature,
        timeout=args.api_timeout,
    )
    task_agent_scorer = TaskAgentScorer(
        api_key=api_key,
        base_url=base_url,
        model=BASE_MODEL,
        timeout=args.api_timeout,
    )
    count = collect_behavior_data(
        tasks=tasks,
        agents=agents,
        runner=runner,
        output_path=args.output,
        resume=not args.no_resume,
        score_provider=task_agent_scorer.score,
    )
    print(f"Collected {count} new task-agent records.")


if __name__ == "__main__":
    main()
