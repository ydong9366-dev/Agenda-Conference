"""Dataset and feature utilities for compatibility-score regression."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


EMBEDDING_DIM = 384
FEATURE_DIM = EMBEDDING_DIM * 4 + 1
DEFAULT_EMBEDDING_MODEL = Path(os.getenv("AGENDA_EMBEDDING_MODEL", "models/all-MiniLM-L6-v2"))


@dataclass
class EmbeddingPreprocessor:
    """Encode text with the local MiniLM model or a fitted TF-IDF fallback."""

    backend: str
    model_path: str | None = None
    vectorizer: TfidfVectorizer | None = None
    _runtime_model: Any = field(default=None, init=False, repr=False)

    @classmethod
    def fit(
        cls,
        texts: Iterable[str],
        model_path: str | Path = DEFAULT_EMBEDDING_MODEL,
    ) -> "EmbeddingPreprocessor":
        path = Path(model_path)
        try:
            from sentence_transformers import SentenceTransformer

            if path.exists():
                model = SentenceTransformer(str(path))
                dimension = model.get_sentence_embedding_dimension()
                if dimension != EMBEDDING_DIM:
                    raise ValueError(
                        f"Embedding dimension must be {EMBEDDING_DIM}, got {dimension}"
                    )
                return cls(backend="sentence_transformer", model_path=str(path))
        except Exception as error:
            print(f"[ScoreMLP] MiniLM unavailable; using TF-IDF fallback: {error}")

        vectorizer = TfidfVectorizer(
            max_features=EMBEDDING_DIM,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        vectorizer.fit(list(texts))
        return cls(backend="tfidf", vectorizer=vectorizer)

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        text_list = list(texts)
        if self.backend == "sentence_transformer":
            try:
                from sentence_transformers import SentenceTransformer

                if getattr(self, "_runtime_model", None) is None:
                    self._runtime_model = SentenceTransformer(self.model_path)
                embeddings = self._runtime_model.encode(
                    text_list,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            except ImportError:
                from transformers import AutoModel, AutoTokenizer
                import torch

                tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path, local_files_only=True
                )
                model = AutoModel.from_pretrained(
                    self.model_path, local_files_only=True
                )
                model.eval()
                encoded = tokenizer(
                    text_list,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                with torch.no_grad():
                    output = model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                embeddings = ((output * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)).numpy()
        else:
            if self.vectorizer is None:
                raise ValueError("TF-IDF vectorizer is missing")
            embeddings = self.vectorizer.transform(text_list).toarray()

        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        if embeddings.shape[1] < EMBEDDING_DIM:
            embeddings = np.pad(
                embeddings,
                ((0, 0), (0, EMBEDDING_DIM - embeddings.shape[1])),
            )
        if embeddings.shape[1] != EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EMBEDDING_DIM} embedding dimensions, got {embeddings.shape[1]}"
            )
        return embeddings

    def save(self, path: str | Path) -> None:
        with Path(path).open("wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, path: str | Path) -> "EmbeddingPreprocessor":
        with Path(path).open("rb") as file:
            preprocessor = pickle.load(file)
        if not isinstance(preprocessor, cls):
            raise ValueError(f"Invalid preprocessor file: {path}")
        return preprocessor


def load_score_rows(input_path: str | Path) -> list[dict[str, Any]]:
    """Load valid score rows and keep the latest row for each pair."""

    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    with Path(input_path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {line_number}: {error}") from error
            required = ("dataset", "split", "task_id", "agent_id", "task_text", "agent_description", "hybrid_score")
            if any(field not in row for field in required):
                continue
            try:
                score = float(row["hybrid_score"])
            except (TypeError, ValueError):
                continue
            if not 0.0 <= score <= 1.0:
                continue
            key = (
                str(row["dataset"]),
                str(row["split"]),
                str(row["task_id"]),
                str(row["agent_id"]),
            )
            row["hybrid_score"] = score
            latest[key] = row
    return list(latest.values())


def split_rows_by_task(
    rows: list[dict[str, Any]],
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split by complete task groups, preserving dataset proportions."""

    if not 0.0 < validation_ratio < 1.0 or not 0.0 < test_ratio < 1.0:
        raise ValueError("validation_ratio and test_ratio must be between 0 and 1")
    if validation_ratio + test_ratio >= 1.0:
        raise ValueError("validation_ratio + test_ratio must be less than 1")

    grouped_tasks: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    for row in rows:
        group_key = (str(row["dataset"]), str(row["split"]))
        task_key = (*group_key, str(row["task_id"]))
        if task_key not in grouped_tasks.setdefault(group_key, []):
            grouped_tasks[group_key].append(task_key)

    rng = np.random.default_rng(seed)
    validation_tasks: set[tuple[str, str, str]] = set()
    test_tasks: set[tuple[str, str, str]] = set()
    for task_keys in grouped_tasks.values():
        rng.shuffle(task_keys)
        if len(task_keys) < 3:
            continue
        validation_count = max(1, round(len(task_keys) * validation_ratio))
        test_count = max(1, round(len(task_keys) * test_ratio))
        while validation_count + test_count >= len(task_keys):
            if validation_count >= test_count:
                validation_count -= 1
            else:
                test_count -= 1
        validation_tasks.update(task_keys[:validation_count])
        test_tasks.update(task_keys[validation_count : validation_count + test_count])

    train_rows = [
        row
        for row in rows
        if (str(row["dataset"]), str(row["split"]), str(row["task_id"]))
        not in validation_tasks | test_tasks
    ]
    validation_rows = [
        row
        for row in rows
        if (str(row["dataset"]), str(row["split"]), str(row["task_id"]))
        in validation_tasks
    ]
    test_rows = [
        row
        for row in rows
        if (str(row["dataset"]), str(row["split"]), str(row["task_id"]))
        in test_tasks
    ]
    return train_rows, validation_rows, test_rows


def build_features(
    rows: list[dict[str, Any]],
    preprocessor: EmbeddingPreprocessor,
) -> tuple[np.ndarray, np.ndarray]:
    """Build [task, agent, product, difference, cosine] features."""

    task_embeddings = preprocessor.encode([str(row["task_text"]) for row in rows])
    agent_embeddings = preprocessor.encode(
        [str(row["agent_description"]) for row in rows]
    )
    features = []
    targets = []
    for index, row in enumerate(rows):
        cosine_score = row.get("cosine_score")
        if cosine_score is None:
            raise ValueError(f"Missing cosine_score for {row['task_id']}/{row['agent_id']}")
        task_embedding = task_embeddings[index]
        agent_embedding = agent_embeddings[index]
        features.append(
            np.concatenate(
                [
                    task_embedding,
                    agent_embedding,
                    task_embedding * agent_embedding,
                    np.abs(task_embedding - agent_embedding),
                    [float(cosine_score)],
                ]
            )
        )
        targets.append(float(row["hybrid_score"]))
    feature_array = np.asarray(features, dtype=np.float32)
    target_array = np.asarray(targets, dtype=np.float32)
    if feature_array.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected feature dimension {FEATURE_DIM}, got {feature_array.shape[1]}")
    return feature_array, target_array
