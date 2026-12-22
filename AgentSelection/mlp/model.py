"""MLP model definitions."""

from __future__ import annotations

import torch
from torch import nn


class SuccessProbabilityMLP(nn.Module):
    """Predict the probability that one agent solves one task."""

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
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def resolve_device(requested: str | None = None) -> torch.device:
    """Choose a usable device and fall back when CUDA kernels are unavailable."""

    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except Exception as error:
            print(f"[MLP] CUDA unavailable; using CPU: {error}")
    return torch.device("cpu")
