"""Inference utilities for new task-agent pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from AgentSelection.mlp.dataset import EmbeddingPreprocessor, FEATURE_DIM
from AgentSelection.mlp.model import SuccessProbabilityMLP, resolve_device


class MLPPredictor:
    """Load a trained MLP and predict one probability per candidate agent."""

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
        self.model = SuccessProbabilityMLP(input_dim=checkpoint["input_dim"])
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
            score = agent.get("agent_score")
            if score is None:
                raise ValueError(f"Missing agent_score for {agent.get('agent_id')}")
            features.append(
                np.concatenate(
                    [
                        task_embedding,
                        agent_embedding,
                        task_embedding * agent_embedding,
                        np.abs(task_embedding - agent_embedding),
                        [float(score)],
                    ]
                )
            )
        with torch.no_grad():
            probabilities = torch.sigmoid(
                self.model(torch.from_numpy(np.asarray(features, dtype=np.float32)).to(self.device))
            ).cpu().numpy()
        return [
            {
                "agent_id": agent.get("agent_id"),
                "agent_name": agent.get("agent_name"),
                "success_probability": float(probability),
            }
            for agent, probability in zip(agent_list, probabilities)
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict task-agent success probabilities.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--task-text", required=True)
    parser.add_argument(
        "--agents-json",
        required=True,
        help="JSON 文件，内容为含 agent_id、agent_name、agent_description、agent_score 的列表",
    )
    args = parser.parse_args()
    agents = json.loads(Path(args.agents_json).read_text(encoding="utf-8"))
    predictions = MLPPredictor(args.model_dir).predict(args.task_text, agents)
    print(json.dumps(predictions, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
