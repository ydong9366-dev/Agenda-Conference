"""Use the project's existing LLM scorer for task-agent matching scores."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

from ExperimentDy.LLM_score import LLMScorer

from AgentSelection.agent_runner import AgentSpec
from AgentSelection.data_loader import TaskRecord
from AgentSelection.model_config import BASE_MODEL


EMBEDDING_MODEL_PATH = Path(os.getenv("AGENDA_EMBEDDING_MODEL", "models/all-MiniLM-L6-v2"))


class TaskAgentScorer:
    """Score how suitable each candidate agent is for one task."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = BASE_MODEL,
        timeout: float = 180.0,
        llm_weight: float = 0.5,
    ) -> None:
        if not 0.0 <= llm_weight <= 1.0:
            raise ValueError("llm_weight must be between 0 and 1")

        self.model = model
        self.llm_weight = llm_weight
        self.embedding_model = (
            SentenceTransformer(str(EMBEDDING_MODEL_PATH))
            if SentenceTransformer is not None and EMBEDDING_MODEL_PATH.exists()
            else None
        )
        self.scorer = LLMScorer(
            use_llm=True,
            model=model,
            max_retries=1,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            debug=False,
        )

    def score(
        self,
        task: TaskRecord,
        agents: Iterable[AgentSpec],
    ) -> dict[str, float]:
        details = self.score_details(task, agents)
        return {
            agent_id: values["hybrid_score"]
            for agent_id, values in details.items()
        }

    def score_details(
        self,
        task: TaskRecord,
        agents: Iterable[AgentSpec],
    ) -> dict[str, dict[str, float]]:
        """Return cosine, LLM, and hybrid scores for every agent."""
        agent_list = list(agents)
        descriptions = [agent.description for agent in agent_list]

        # 计算任务与智能体描述的余弦相似度，并映射到 0~1。
        texts = [task.prompt, *descriptions]
        if self.embedding_model is not None:
            embeddings = self.embedding_model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        else:
            # 未安装语义向量模型时，使用共同词表生成 TF-IDF 向量。
            embeddings = TfidfVectorizer(max_features=2000).fit_transform(texts).toarray()
        task_embedding = embeddings[0]
        agent_embeddings = embeddings[1:]
        task_norm = np.linalg.norm(task_embedding)
        agent_norms = np.linalg.norm(agent_embeddings, axis=1)
        cosine_scores = (agent_embeddings @ task_embedding) / (
            agent_norms * task_norm + 1e-12
        )
        cosine_scores = np.clip((1.0 + cosine_scores) / 2.0, 0.0, 1.0)

        # 保留连续的 LLM 分数参与融合，避免五级量化损失适配度信息。
        raw_llm_scores = np.asarray(
            self.scorer.get_batch_scores(task.prompt, descriptions),
            dtype=float,
        )
        raw_llm_scores = np.clip(raw_llm_scores, 0.0, 1.0)
        quantized_llm_scores = np.clip(
            np.round(raw_llm_scores * 4.0) / 4.0,
            0.0,
            1.0,
        )
        scores = (
            (1.0 - self.llm_weight) * cosine_scores
            + self.llm_weight * raw_llm_scores
        )

        return {
            agent.agent_id: {
                "cosine_score": min(1.0, max(0.0, float(cosine_score))),
                "llm_score": min(1.0, max(0.0, float(llm_score))),
                "llm_score_quantized": min(
                    1.0,
                    max(0.0, float(quantized_llm_score)),
                ),
                "hybrid_score": min(1.0, max(0.0, float(hybrid_score))),
            }
            for agent, cosine_score, llm_score, quantized_llm_score, hybrid_score in zip(
                agent_list,
                cosine_scores,
                raw_llm_scores,
                quantized_llm_scores,
                scores,
            )
        }
