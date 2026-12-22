"""Read MemoryArena task groups without shuffling or flattening sessions."""

import json
from pathlib import Path


class MemoryArenaDataset:
    """Each item is one original task group, not an independent QA sample."""

    def __init__(self, path):
        path = Path(path)
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq
            self._records = pq.read_table(path).to_pylist()
        elif path.suffix == ".jsonl":
            self._records = [json.loads(line) for line in
                             path.read_text(encoding="utf-8-sig").splitlines()
                             if line.strip()]
        elif path.suffix == ".json":
            self._records = json.loads(path.read_text(encoding="utf-8-sig"))
        else:
            raise ValueError(f"Unsupported MemoryArena file format: {path}")
        if not isinstance(self._records, list) or not all(
                isinstance(record, dict) for record in self._records):
            raise ValueError("MemoryArena data must be a list of task-group objects")

    @staticmethod
    def get_domain():
        return "memoryarena"

    def __len__(self):
        return len(self._records)

    def __getitem__(self, index):
        return self._records[index]

    @staticmethod
    def reasoning_sessions(record):
        """Yield ordered formal-reasoning sessions, with targets separate."""
        questions = record["questions"]
        answers = record["answers"]
        backgrounds = record["backgrounds"]
        if not all(isinstance(values, list) for values in
                   (questions, answers, backgrounds)):
            raise ValueError("Reasoning session fields must be lists")
        if not len(questions) == len(answers) == len(backgrounds):
            raise ValueError("Reasoning questions/answers/backgrounds lengths differ")
        for index, (question, answer, background) in enumerate(
                zip(questions, answers, backgrounds)):
            yield {"session_index": index, "question": question,
                   "background": background, "reference_answer": answer}
