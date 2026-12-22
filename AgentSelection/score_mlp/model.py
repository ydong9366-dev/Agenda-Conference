"""MLP model for continuous task-agent compatibility scores."""

from __future__ import annotations

import torch
from torch import nn


class CompatibilityScoreMLP(nn.Module):
    """Predict a compatibility score in the range [0, 1]."""

    def __init__(self, input_dim: int = 1537, dropout: float = 0.15) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def resolve_device(requested: str | None = None) -> torch.device:
    if requested and requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            print("[ScoreMLP] CUDA unavailable; using CPU")
            return torch.device("cpu")
        return torch.device(requested)
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except Exception as error:
            print(f"[ScoreMLP] CUDA unavailable; using CPU: {error}")
    return torch.device("cpu")
