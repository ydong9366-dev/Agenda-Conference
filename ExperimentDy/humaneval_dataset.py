"""Dataset adapter for official HumanEval execution in ExperimentDy."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

from AgentSelection.agent_runner import evaluate_humaneval
from AgentSelection.data_loader import TaskRecord

DEFAULT_EVAL_PATH = Path(__file__).resolve().parents[1] / "datasets/humaneval/humaneval-py.jsonl"


def _task_key(record):
    value = str(record.get("task_id", record.get("name", "")))
    match = re.fullmatch(r"HumanEval[/_](\d+)(?:_.*)?", value, re.IGNORECASE)
    return f"HumanEval/{int(match.group(1))}" if match else value


def _prompt_hash(record):
    prompt = " ".join(unicodedata.normalize("NFKC", record["prompt"]).split())
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


class HumanEvalExperimentDataset:
    """Expose HumanEval records through the shared VGAE interface."""

    def __init__(
        self,
        path: str | Path = "datasets/humaneval/humaneval-py.jsonl",
        evaluation_timeout: float = 5.0,
    ) -> None:
        self.path = Path(path)
        if not math.isfinite(evaluation_timeout) or evaluation_timeout <= 0:
            raise ValueError("evaluation-timeout must be finite and positive")
        self.evaluation_timeout = evaluation_timeout
        self._records = self._load(self.path)

    @staticmethod
    def _load(path: Path) -> List[Dict[str, Any]]:
        records = []
        seen_ids, seen_prompts = set(), set()
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, 1):
                line = line.strip()
                if line:
                    record = json.loads(line)
                    if (not isinstance(record, dict) or any(
                        not isinstance(record.get(key), str) or not record[key].strip()
                        for key in ("prompt", "test", "entry_point")
                    ) or not record["entry_point"].isidentifier()):
                        raise ValueError(f"Invalid HumanEval record at {path}:{line_number}")
                    try:
                        tree = ast.parse(record["test"])
                    except SyntaxError as error:
                        raise ValueError(f"Invalid HumanEval test at {path}:{line_number}") from error
                    if not any(isinstance(node, ast.FunctionDef) and node.name == "check"
                               for node in tree.body):
                        raise ValueError(f"Missing HumanEval check at {path}:{line_number}")
                    key, prompt = _task_key(record), _prompt_hash(record)
                    if (key and key in seen_ids) or prompt in seen_prompts:
                        raise ValueError(f"Duplicate HumanEval task at {path}:{line_number}")
                    seen_ids.add(key)
                    seen_prompts.add(prompt)
                    records.append(record)
        return records

    def dataset_identity(self) -> Dict[str, Any]:
        records = [(_task_key(r), r["prompt"], r["entry_point"], r["test"]) for r in self._records]
        return {
            "dataset": "humaneval", "version": 1,
            "records_sha256": hashlib.sha256(
                json.dumps(records, ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            "task_ids": [_task_key(r) for r in self._records if _task_key(r)],
            "prompt_hashes": [_prompt_hash(r) for r in self._records],
        }

    def assert_disjoint(self, other: "HumanEvalExperimentDataset") -> None:
        self.assert_not_in_training(other.dataset_identity())

    def assert_not_in_training(self, identity: Dict[str, Any] | None) -> None:
        if (not isinstance(identity, dict) or identity.get("dataset") != "humaneval"
                or not isinstance(identity.get("task_ids"), list)
                or not isinstance(identity.get("prompt_hashes"), list)
                or not identity["prompt_hashes"]):
            raise ValueError("Missing HumanEval dataset identity; cannot verify evaluation isolation")
        current = self.dataset_identity()
        if (set(current["task_ids"]) & set(identity["task_ids"])
                or set(current["prompt_hashes"]) & set(identity["prompt_hashes"])):
            raise ValueError("HumanEval training/evaluation overlap in task IDs or prompts")

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self._records[index]

    @staticmethod
    def record_to_input(record: Dict[str, Any]) -> Dict[str, str]:
        return {"task": str(record["prompt"])}

    @staticmethod
    def str_task_to_input(task: str) -> Dict[str, str]:
        return {"task": task}

    @staticmethod
    def record_to_target_answer(record: Dict[str, Any]) -> str:
        return "passed"

    def evaluate_answer(
        self,
        raw_answer: Any,
        record: Dict[str, Any],
    ) -> tuple[str, str, bool]:
        result, _ = self.evaluate_answer_with_details(raw_answer, record)
        return result

    def evaluate_answer_with_details(self, raw_answer, record):
        while isinstance(raw_answer, (list, tuple)):
            raw_answer = next((item for item in raw_answer if item), "")

        task = TaskRecord(
            task_id=str(record.get("task_id", record.get("name", "humaneval"))),
            dataset="humaneval",
            split="unknown",
            prompt=str(record["prompt"]),
            reference_answer=None,
            metadata={
                "test": record.get("test"),
                "entry_point": record.get("entry_point"),
            },
        )
        code, correct, error = evaluate_humaneval(
            "" if raw_answer is None else str(raw_answer),
            task,
            self.evaluation_timeout,
        )
        result = ("passed" if correct else "failed"), "passed", correct
        return result, {
            "task_id": task.task_id,
            "raw_answer": raw_answer,
            "extracted_code": code,
            "evaluation_error": error,
            "evaluation_timeout": self.evaluation_timeout,
        }

    def subset(self, start: int = 0, limit: int | None = None) -> "HumanEvalExperimentDataset":
        selected = self._records[start:] if limit is None else self._records[start : start + limit]
        dataset = object.__new__(HumanEvalExperimentDataset)
        dataset.path = self.path
        dataset.evaluation_timeout = self.evaluation_timeout
        dataset._records = selected
        return dataset
