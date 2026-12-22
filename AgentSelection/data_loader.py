"""Load benchmark tasks into a common representation."""

from __future__ import annotations

import ast
import csv
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from datasets.mmlupro_dataset import MMLUProDataset


@dataclass
class TaskRecord:
    """A task normalized for agent evaluation."""

    task_id: str
    dataset: str
    split: str
    prompt: str
    reference_answer: Optional[str]
    metadata: dict[str, Any] = field(default_factory=dict)


def load_tasks(
    input_path: str | Path,
    dataset: str,
    split: str = "unknown",
    limit: Optional[int] = None,
    seed: int = 42,
    per_category: Optional[int] = None,
) -> list[TaskRecord]:
    """Load tasks and optionally sample them reproducibly."""

    if limit is not None and per_category is not None:
        raise ValueError("limit and per_category cannot be used together")
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    if per_category is not None and per_category < 0:
        raise ValueError("per_category must be non-negative")

    path = Path(input_path)
    if path.is_dir():
        files = sorted(
            [*path.rglob("*.csv"), *path.rglob("*.jsonl"), *path.rglob("*.json")]
        )
        tasks = [task for file_path in files for task in _load_file(file_path, dataset, split)]
    else:
        tasks = _load_file(path, dataset, split)

    if per_category is not None:
        grouped: dict[str, list[TaskRecord]] = {}
        for task in tasks:
            category = str(
                task.metadata.get("category")
                or task.metadata.get("subject")
                or "uncategorized"
            )
            grouped.setdefault(category, []).append(task)

        rng = random.Random(seed)
        sampled_tasks: list[TaskRecord] = []
        # 每个学科独立抽样，避免全局随机采样造成学科分布失衡。
        for category in sorted(grouped):
            category_tasks = grouped[category]
            rng.shuffle(category_tasks)
            sampled_tasks.extend(category_tasks[:per_category])
        tasks = sampled_tasks
    elif limit is not None:
        rng = random.Random(seed)
        rng.shuffle(tasks)
        tasks = tasks[:limit]

    return tasks


def _load_file(path: Path, dataset: str, split: str) -> list[TaskRecord]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return _load_csv(path, dataset, split)
    if suffix in {".jsonl", ".json"}:
        return _load_json_lines(path, dataset, split)
    raise ValueError(f"Unsupported task file format: {path}")


def _load_csv(path: Path, dataset: str, split: str) -> list[TaskRecord]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))

    if not rows:
        return []

    has_header = _looks_like_header(rows[0])
    if has_header:
        headers = [cell.strip() for cell in rows[0]]
        return [
            _from_mapping(
                dict(zip(headers, row)),
                task_id=f"{path.stem}_{index}",
                dataset=dataset,
                split=split,
                source_file=path,
                row_index=index,
            )
            for index, row in enumerate(rows[1:])
            if row
        ]

    # MMLU 原始 CSV 没有表头，格式为：问题、A、B、C、D、正确答案。
    tasks: list[TaskRecord] = []
    for index, row in enumerate(rows):
        if len(row) < 2:
            continue
        prompt = _build_positional_prompt(row)
        reference = row[-1].strip() if len(row) >= 6 else None
        tasks.append(
            TaskRecord(
                task_id=f"{path.stem}_{index}",
                dataset=dataset,
                split=split,
                prompt=prompt,
                reference_answer=reference,
                metadata={"source_file": str(path), "row_index": index},
            )
        )
    return tasks


def _load_json_lines(path: Path, dataset: str, split: str) -> list[TaskRecord]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    raw_records = json.loads(text) if path.suffix.lower() == ".json" else [
        json.loads(line) for line in text.splitlines() if line.strip()
    ]
    if isinstance(raw_records, dict):
        raw_records = [raw_records]

    tasks: list[TaskRecord] = []
    for index, record in enumerate(raw_records):
        if not isinstance(record, dict):
            raise ValueError(f"Each JSON task must be an object: {path}:{index + 1}")
        task_id = str(record.get("task_id") or record.get("name") or f"{path.stem}_{index}")
        prompt = str(record.get("question") or record.get("task") or record.get("prompt") or "")
        reference = record.get("reference_answer", record.get("answer"))
        if dataset.lower() in {"gsm8k", "gsm-8k"} and reference is not None:
            reference = _extract_gsm8k_answer(str(reference))
        metadata = {"source_file": str(path), "row_index": index, **record}
        tasks.append(
            TaskRecord(
                task_id=task_id,
                dataset=dataset,
                split=split,
                prompt=prompt,
                reference_answer=None if reference in (None, "") else str(reference),
                metadata=metadata,
            )
        )
    return tasks


def _from_mapping(
    record: dict[str, str],
    task_id: str,
    dataset: str,
    split: str,
    source_file: Optional[Path] = None,
    row_index: Optional[int] = None,
) -> TaskRecord:
    normalized = {str(key).strip().lower(): value for key, value in record.items()}
    question = _first_value(normalized, "question", "stem", "task", "prompt")
    options = _parse_options(normalized, dataset=dataset)
    prompt = _build_prompt(question, options) if options else question
    reference = _first_value(normalized, "answer", "correct_answer", "target", "label")
    if dataset.lower() in {"gsm8k", "gsm-8k"} and reference:
        reference = _extract_gsm8k_answer(reference)
    metadata = {
        "source_file": str(source_file) if source_file else record.get("source_file", ""),
        "row_index": row_index,
    }
    for key in ("category", "subject", "domain", "src"):
        if normalized.get(key):
            metadata[key] = normalized[key].strip()
    return TaskRecord(
        task_id=task_id,
        dataset=dataset,
        split=split,
        prompt=prompt,
        reference_answer=reference or None,
        metadata=metadata,
    )


def _parse_options(
    record: dict[str, str],
    dataset: Optional[str] = None,
) -> dict[str, str]:
    raw_options = record.get("options")
    if raw_options:
        if dataset and dataset.lower().replace("-", "") == "mmlupro":
            parsed_options = MMLUProDataset._parse_options(raw_options)
            if parsed_options:
                return {
                    chr(ord("A") + index): value
                    for index, value in enumerate(parsed_options)
                }

        parsed = None
        try:
            parsed = json.loads(raw_options)
        except (json.JSONDecodeError, TypeError):
            try:
                parsed = ast.literal_eval(raw_options)
            except (ValueError, SyntaxError):
                parsed = None

        # MMLU-Pro 有些 CSV 使用无逗号的 NumPy 风格列表。
        # Python 会把相邻字符串字面量自动拼成一个字符串，因此需要逐个提取。
        quoted_tokens = re.findall(
            r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"",
            raw_options,
            flags=re.DOTALL,
        )
        quoted_values = []
        for token in quoted_tokens:
            try:
                quoted_values.append(str(ast.literal_eval(token)))
            except (ValueError, SyntaxError):
                continue
        if len(quoted_values) > 1 and (
            not isinstance(parsed, (list, tuple)) or len(parsed) <= 1
        ):
            parsed = quoted_values

        if isinstance(parsed, dict):
            return {
                str(key).strip().upper(): str(value)
                for key, value in parsed.items()
            }
        if isinstance(parsed, (list, tuple)):
            return {
                chr(ord("A") + index): str(value)
                for index, value in enumerate(parsed)
            }

    options: dict[str, str] = {}
    for letter in "ABCDEFGHIJ":
        value = record.get(letter.lower()) or record.get(f"option_{letter.lower()}")
        if value is not None and value != "":
            options[letter] = value
    return options


def _build_positional_prompt(row: list[str]) -> str:
    options = {
        chr(ord("A") + index): value
        for index, value in enumerate(row[1:-1])
        if value != ""
    }
    return _build_prompt(row[0], options)


def _build_prompt(question: str, options: dict[str, str]) -> str:
    if not options:
        return question
    return question + "\n" + "\n".join(
        f"{letter}. {options[letter]}" for letter in sorted(options)
    )


def _first_value(record: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return str(value).strip()
    return ""


def _looks_like_header(row: list[str]) -> bool:
    names = {cell.strip().lower() for cell in row}
    return bool(names & {"question", "stem", "options", "correct_answer", "answer"})


def _extract_gsm8k_answer(answer: str) -> str:
    marker = "####"
    return answer.split(marker, 1)[1].strip() if marker in answer else answer.strip()
