"""Inference utilities for compatibility-score regression."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from AgentSelection.score_mlp.dataset import EmbeddingPreprocessor, FEATURE_DIM
from AgentSelection.score_mlp.model import CompatibilityScoreMLP, resolve_device


class CompatibilityScorePredictor:
    def __init__(self, model_dir: str | Path, device: str | None = None) -> None:
        model_path = Path(model_dir)
        self.device = resolve_device(device)
        checkpoint = torch.load(
            model_path / "model.pt",
            map_location=self.device,
            weights_only=False,
        )
        if checkpoint.get("input_dim") != FEATURE_DIM:
            raise ValueError(f"Model input dimension must be {FEATURE_DIM}")
        self.preprocessor = EmbeddingPreprocessor.load(model_path / "preprocessor.pkl")
        self.model = CompatibilityScoreMLP(input_dim=checkpoint["input_dim"])
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def predict(
        self,
        task_text: str,
        agents: Iterable[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        agent_list = list(agents)
        if not agent_list:
            return []
        task_embedding = self.preprocessor.encode([task_text])[0]
        agent_embeddings = self.preprocessor.encode(
            [str(agent["agent_description"]) for agent in agent_list]
        )
        features = []
        for agent_embedding, agent in zip(agent_embeddings, agent_list):
            cosine_score = agent.get("cosine_score", agent.get("agent_score"))
            if cosine_score is None:
                raise ValueError(f"Missing cosine_score for {agent.get('agent_id')}")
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
        inputs = torch.from_numpy(np.asarray(features, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            predictions = self.model(inputs).cpu().numpy()
        return [
            {
                "agent_id": agent.get("agent_id"),
                "agent_name": agent.get("agent_name"),
                "compatibility_score": float(prediction),
            }
            for agent, prediction in zip(agent_list, predictions)
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict task-agent compatibility scores.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--task-text", required=True)
    parser.add_argument("--agents-json", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    agents = json.loads(Path(args.agents_json).read_text(encoding="utf-8"))
    predictions = CompatibilityScorePredictor(args.model_dir, args.device).predict(
        args.task_text, agents
    )
    print(json.dumps(predictions, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
