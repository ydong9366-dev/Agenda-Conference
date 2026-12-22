"""Clean task-agent collection results for model training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def clean_jsonl(input_path: str | Path, output_path: str | Path) -> tuple[int, int, int]:
    """Deduplicate records and keep only successfully completed evaluations."""

    latest: dict[tuple[str, str, str, str], dict] = {}
    total = 0
    input_file = Path(input_path)

    with input_file.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {line_number}: {error}") from error

            key = (
                str(row["dataset"]),
                str(row["split"]),
                str(row["task_id"]),
                str(row["agent_id"]),
            )
            total += 1

            # 重试可能追加失败记录，因此优先保留最新的成功记录。
            previous = latest.get(key)
            if previous is None or (
                previous.get("request_status") != "success"
                and row.get("request_status") == "success"
            ):
                latest[key] = row

    cleaned = [
        row
        for row in latest.values()
        if row.get("request_status") == "success"
        and row.get("evaluation_status") in {"passed", "failed"}
    ]
    cleaned.sort(key=lambda row: (str(row["task_id"]), str(row["agent_id"])))

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as file:
        for row in cleaned:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    return total, len(latest), len(cleaned)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean task-agent JSONL results.")
    parser.add_argument("--input", required=True, help="原始 JSONL 文件")
    parser.add_argument("--output", required=True, help="清洗后的 JSONL 文件")
    args = parser.parse_args()

    total, unique, cleaned = clean_jsonl(args.input, args.output)
    print(f"Read {total} rows; found {unique} unique task-agent pairs.")
    print(f"Wrote {cleaned} successful evaluated rows to {args.output}.")
    print(f"Removed {unique - cleaned} task-agent pairs without a successful result.")


if __name__ == "__main__":
    main()
