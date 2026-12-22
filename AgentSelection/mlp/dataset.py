"""Dataset loading and feature construction for MLP training."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer


EMBEDDING_DIM = 384
FEATURE_DIM = EMBEDDING_DIM * 4 + 1
DEFAULT_EMBEDDING_MODEL = Path(os.getenv("AGENDA_EMBEDDING_MODEL", "models/all-MiniLM-L6-v2"))


@dataclass
class EmbeddingPreprocessor:
    """Encode text with MiniLM when available, otherwise fitted TF-IDF."""

    backend: str
    model_path: str | None = None
    vectorizer: TfidfVectorizer | None = None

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
                        f"Embedding model dimension must be {EMBEDDING_DIM}, got {dimension}"
                    )
                return cls(backend="sentence_transformer", model_path=str(path))
        except Exception as error:
            print(f"[MLP] MiniLM unavailable; using TF-IDF fallback: {error}")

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

                model = SentenceTransformer(self.model_path)
                embeddings = model.encode(
                    text_list,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            except ImportError:
                # sentence_transformers 不可用时，直接使用同一目录下的本地 Transformer。
                from transformers import AutoModel, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path,
                    local_files_only=True,
                )
                model = AutoModel.from_pretrained(
                    self.model_path,
                    local_files_only=True,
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
                embeddings = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
                embeddings = embeddings.cpu().numpy()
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


def load_successful_rows(input_path: str | Path) -> list[dict[str, Any]]:
    """Read successful, evaluated records and deduplicate task-agent pairs."""

    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    with Path(input_path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {line_number}: {error}") from error

            if (
                row.get("request_status") != "success"
                or row.get("evaluation_status") not in {"passed", "failed"}
            ):
                continue
            key = (
                str(row["dataset"]),
                str(row["split"]),
                str(row["task_id"]),
                str(row["agent_id"]),
            )
            latest[key] = row
    return list(latest.values())


def split_rows_by_task(
    rows: list[dict[str, Any]],
    validation_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows by task so one task cannot occur in both subsets."""

    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1")

    task_keys = sorted(
        {(str(row["dataset"]), str(row["split"]), str(row["task_id"])) for row in rows}
    )
    rng = np.random.default_rng(seed)
    rng.shuffle(task_keys)
    validation_count = max(1, round(len(task_keys) * validation_ratio))
    validation_tasks = set(task_keys[:validation_count])
    train_rows = [
        row
        for row in rows
        if (str(row["dataset"]), str(row["split"]), str(row["task_id"]))
        not in validation_tasks
    ]
    validation_rows = [
        row
        for row in rows
        if (str(row["dataset"]), str(row["split"]), str(row["task_id"]))
        in validation_tasks
    ]
    return train_rows, validation_rows


def build_features(
    rows: list[dict[str, Any]],
    preprocessor: EmbeddingPreprocessor,
) -> tuple[np.ndarray, np.ndarray]:
    """Build [task, agent, product, absolute difference, score] features."""

    task_texts = [str(row["task_text"]) for row in rows]
    agent_texts = [str(row["agent_description"]) for row in rows]
    task_embeddings = preprocessor.encode(task_texts)
    agent_embeddings = preprocessor.encode(agent_texts)

    features = []
    labels = []
    for index, row in enumerate(rows):
        agent_score = row.get("agent_score")
        if agent_score is None:
            raise ValueError(f"Missing agent_score for {row.get('task_id')}/{row.get('agent_id')}")
        task_embedding = task_embeddings[index]
        agent_embedding = agent_embeddings[index]
        features.append(
            np.concatenate(
                [
                    task_embedding,
                    agent_embedding,
                    task_embedding * agent_embedding,
                    np.abs(task_embedding - agent_embedding),
                    [float(agent_score)],
                ]
            )
        )
        labels.append(float(row["agent_correct"]))

    feature_array = np.asarray(features, dtype=np.float32)
    label_array = np.asarray(labels, dtype=np.float32)
    if feature_array.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected feature dimension {FEATURE_DIM}, got {feature_array.shape[1]}")
    return feature_array, label_array
