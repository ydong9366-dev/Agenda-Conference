"""Dataset adapter for the ExperimentDy GSM8K training and evaluation flow."""

from __future__ import annotations

import json
import hashlib
import re
import unicodedata
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_EVAL_PATH = Path(__file__).resolve().parents[1] / "datasets/gsm8k/gsm8k.jsonl"
_NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+|(?=\.\d))(?:\.\d+)?(?:[eE][-+]?\d+)?"


def _question_hash(question: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFKC", question).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class GSM8KExperimentDataset:
    """Expose GSM8K records through the interface used by the VGAE trainer."""

    def __init__(self, path: str | Path = "datasets/gsm8k/gsm8k.jsonl") -> None:
        self.path = Path(path)
        self._records = self._load(self.path)

    @staticmethod
    def _load(path: Path) -> List[Dict[str, str]]:
        records = []
        seen = set()
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, 1):
                line = line.strip()
                if line:
                    record = json.loads(line)
                    if (not isinstance(record, dict)
                            or not isinstance(record.get("question"), str)
                            or not record["question"].strip()
                            or not isinstance(record.get("answer"), str)
                            or not GSM8KExperimentDataset.record_to_target_answer(record)):
                        raise ValueError(f"Invalid GSM8K record at {path}:{line_number}")
                    key = _question_hash(record["question"])
                    if key in seen:
                        raise ValueError(f"Duplicate GSM8K question at {path}:{line_number}")
                    seen.add(key)
                    records.append(record)
        return records

    def dataset_identity(self) -> Dict[str, Any]:
        records = [(record["question"], record["answer"]) for record in self._records]
        return {
            "dataset": "gsm8k", "version": 1,
            "records_sha256": hashlib.sha256(
                json.dumps(records, ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            "question_hashes": [_question_hash(record["question"]) for record in self._records],
        }

    def assert_disjoint(self, other: "GSM8KExperimentDataset") -> None:
        self.assert_not_in_training(other.dataset_identity())

    def assert_not_in_training(self, identity: Dict[str, Any] | None) -> None:
        if not isinstance(identity, dict) or identity.get("dataset") != "gsm8k":
            raise ValueError("Missing GSM8K training dataset identity; cannot verify evaluation isolation")
        if not isinstance(identity.get("question_hashes"), list):
            raise ValueError("GSM8K dataset identity is missing question hashes")
        overlap = set(self.dataset_identity()["question_hashes"]) & set(identity["question_hashes"])
        if overlap:
            raise ValueError(f"GSM8K training/evaluation overlap: {len(overlap)} questions")

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> Dict[str, str]:
        return self._records[index]

    @staticmethod
    def record_to_input(record: Dict[str, str]) -> Dict[str, Any]:
        return {"task": str(record["question"])}

    @staticmethod
    def str_task_to_input(task: str) -> Dict[str, str]:
        return {"task": task}

    @staticmethod
    def record_to_target_answer(record: Dict[str, str]) -> str:
        answer = str(record["answer"])
        return GSM8KExperimentDataset.postprocess_answer(answer.split("####", 1)[-1])

    @staticmethod
    def postprocess_answer(answer: Any) -> str:
        while isinstance(answer, (list, tuple)):
            answer = next((item for item in answer if item), "")
        text = "" if answer is None else str(answer)
        # Prefer the last explicit answer, never a number in later commentary.
        markers = list(re.finditer(
            r"####\s*|(?:final[_ ]answer\s*[:=]|(?:the\s+)?answer\s*(?:is\b|:))\s*"
            r"|\\boxed\{([^{}]*)\}", text, re.IGNORECASE,
        ))
        if markers:
            marker = markers[-1]
            candidate = marker.group(1) if marker.group(1) is not None else text[marker.end():].split("\n", 1)[0]
            candidate = candidate.strip().lstrip("*$ ")
            number = re.match(_NUMBER, candidate)
            if not number:
                return ""
            tail = candidate[number.end():]
            if tail.startswith(("/", "e", "E", ",")) or re.match(r"\.\d", tail):
                return ""
        else:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            candidate = lines[-1].strip("*$ ") if lines else ""
            number = re.fullmatch(_NUMBER + r"\.?", candidate)
        if not number:
            return ""
        value = Decimal(number.group().rstrip(".").replace(",", ""))
        if value == 0:
            return "0"
        normalized = format(value, "f")
        return normalized.rstrip("0").rstrip(".") if "." in normalized else normalized

    def subset(self, start: int = 0, limit: int | None = None) -> "GSM8KExperimentDataset":
        selected = self._records[start:] if limit is None else self._records[start : start + limit]
        dataset = object.__new__(GSM8KExperimentDataset)
        dataset.path = self.path
        dataset._records = selected
        return dataset
