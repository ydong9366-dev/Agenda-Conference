"""Task-profile clustering and soft coverage for the F2 utility."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


@dataclass
class CapabilityCoverageModel:
    """Represent latent task-demand profiles learned from score records."""

    centers: np.ndarray
    agent_ids: tuple[str, ...]
    agent_coverages: np.ndarray
    temperature: float = 0.25
    selected_k: int = 1
    silhouette: float | None = None
    silhouette_scores: dict[int, float] | None = None

    @classmethod
    def fit_from_score_rows(
        cls,
        rows: Iterable[Mapping[str, Any]],
        agent_ids: Iterable[str],
        max_clusters: int = 8,
        seed: int = 42,
        temperature: float = 0.25,
        n_clusters: int | None = None,
    ) -> "CapabilityCoverageModel":
        ordered_agent_ids = tuple(str(agent_id) for agent_id in agent_ids)
        if not ordered_agent_ids:
            raise ValueError("At least one agent id is required")
        if max_clusters < 1:
            raise ValueError("max_clusters must be positive")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")

        task_scores: dict[tuple[str, str, str], dict[str, float]] = {}
        for row in rows:
            try:
                task_key = (
                    str(row.get("dataset", "")),
                    str(row.get("split", "")),
                    str(row["task_id"]),
                )
                agent_id = str(row["agent_id"])
                score = float(row["hybrid_score"])
            except (KeyError, TypeError, ValueError):
                continue
            if agent_id in ordered_agent_ids and 0.0 <= score <= 1.0:
                task_scores.setdefault(task_key, {})[agent_id] = score

        profiles = np.asarray(
            [
                [scores[agent_id] for agent_id in ordered_agent_ids]
                for scores in task_scores.values()
                if all(agent_id in scores for agent_id in ordered_agent_ids)
            ],
            dtype=np.float32,
        )
        if profiles.size == 0:
            raise ValueError("No complete task-agent score profiles were found")

        profile_vectors = _normalize_profiles(profiles)
        task_count = len(profile_vectors)
        if task_count == 1:
            return cls(
                centers=profile_vectors,
                agent_ids=ordered_agent_ids,
                agent_coverages=profiles.copy(),
                temperature=temperature,
                selected_k=1,
            )

        if n_clusters is not None:
            if not 1 <= n_clusters <= task_count:
                raise ValueError("n_clusters must be between 1 and task count")
            silhouette_scores: dict[int, float] = {}
            candidate_k = range(2, min(max_clusters, task_count - 1) + 1)
            for cluster_count in candidate_k:
                clustering = KMeans(
                    n_clusters=cluster_count,
                    random_state=seed,
                    n_init=10,
                )
                labels_for_score = clustering.fit_predict(profile_vectors)
                if len(np.unique(labels_for_score)) < 2:
                    continue
                silhouette_scores[cluster_count] = float(
                    silhouette_score(
                        profile_vectors,
                        labels_for_score,
                        metric="cosine",
                    )
                )
            selected_k = n_clusters
            if selected_k == 1:
                labels = np.zeros(task_count, dtype=int)
                centers = profile_vectors.mean(axis=0, keepdims=True)
                selected_silhouette = None
            else:
                clustering = KMeans(
                    n_clusters=selected_k,
                    random_state=seed,
                    n_init=10,
                )
                labels = clustering.fit_predict(profile_vectors)
                centers = clustering.cluster_centers_
                selected_silhouette = silhouette_scores.get(selected_k)
            return cls(
                centers=_normalize(centers),
                agent_ids=ordered_agent_ids,
                agent_coverages=_mean_coverages(profiles, labels, selected_k),
                temperature=temperature,
                selected_k=selected_k,
                silhouette=selected_silhouette,
                silhouette_scores=silhouette_scores,
            )

        candidate_k = range(2, min(max_clusters, task_count - 1) + 1)
        best_k = 1
        best_silhouette: float | None = None
        silhouette_scores: dict[int, float] = {}
        for cluster_count in candidate_k:
            clustering = KMeans(
                n_clusters=cluster_count,
                random_state=seed,
                n_init=10,
            )
            labels = clustering.fit_predict(profile_vectors)
            if len(np.unique(labels)) < 2:
                continue
            score = float(
                silhouette_score(profile_vectors, labels, metric="cosine")
            )
            silhouette_scores[cluster_count] = score
            if best_silhouette is None or score > best_silhouette:
                best_k = cluster_count
                best_silhouette = score

        if best_k == 1:
            labels = np.zeros(task_count, dtype=int)
            centers = profile_vectors.mean(axis=0, keepdims=True)
        else:
            clustering = KMeans(n_clusters=best_k, random_state=seed, n_init=10)
            labels = clustering.fit_predict(profile_vectors)
            centers = clustering.cluster_centers_
        return cls(
            centers=_normalize(centers),
            agent_ids=ordered_agent_ids,
            agent_coverages=_mean_coverages(profiles, labels, best_k),
            temperature=temperature,
            selected_k=best_k,
            silhouette=best_silhouette,
            silhouette_scores=silhouette_scores,
        )

    def from_agent_scores(
        self,
        agent_scores: Mapping[str, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Infer task-cluster weights from predicted scores for a new task."""

        missing = [
            agent_id for agent_id in self.agent_ids if agent_id not in agent_scores
        ]
        if missing:
            raise ValueError(f"Missing scores for agents: {missing}")
        scores = np.asarray(
            [[float(agent_scores[agent_id]) for agent_id in self.agent_ids]],
            dtype=np.float32,
        )
        profile = _normalize_profiles(scores)[0]
        similarities = np.clip(self.centers @ profile, -1.0, 1.0)
        logits = similarities / self.temperature
        logits -= logits.max()
        weights = np.exp(logits)
        weights /= weights.sum()
        return weights.astype(np.float32), self.agent_coverages.astype(np.float32)

    def save(self, path: str | Path) -> None:
        with Path(path).open("wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, path: str | Path) -> "CapabilityCoverageModel":
        with Path(path).open("rb") as file:
            model = pickle.load(file)
        if not isinstance(model, cls):
            raise ValueError(f"Invalid capability model: {path}")
        return model


def _normalize_profiles(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    centered = scores - scores.mean(axis=1, keepdims=True)
    centered_norms = np.linalg.norm(centered, axis=1, keepdims=True)
    score_norms = np.linalg.norm(scores, axis=1, keepdims=True)
    profiles = centered / np.maximum(centered_norms, 1e-12)
    fallback = centered_norms[:, 0] <= 1e-12
    if np.any(fallback):
        profiles[fallback] = scores[fallback] / np.maximum(
            score_norms[fallback], 1e-12
        )
    return profiles


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def _mean_coverages(
    scores: np.ndarray,
    labels: np.ndarray,
    cluster_count: int,
) -> np.ndarray:
    coverages = np.zeros((scores.shape[1], cluster_count), dtype=np.float32)
    for cluster_index in range(cluster_count):
        members = scores[labels == cluster_index]
        if len(members) == 0:
            raise ValueError("K-means produced an empty task cluster")
        coverages[:, cluster_index] = members.mean(axis=0)
    return np.clip(coverages, 0.0, 1.0)
