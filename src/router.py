"""DatasetRouter: 384-d DINOv2 feature -> 12-way subset prediction."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class DatasetRouter(nn.Module):
    def __init__(self, in_dim: int = 384, hidden_dim: int = 256, n_subsets: int = 12,
                 dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, n_subsets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "DatasetRouter":
        state = torch.load(str(path), map_location=device)
        # Infer dims from state dict for flexibility.
        in_dim = state["fc1.weight"].shape[1]
        hidden_dim = state["fc1.weight"].shape[0]
        n_subsets = state["fc2.weight"].shape[0]
        model = cls(in_dim=in_dim, hidden_dim=hidden_dim, n_subsets=n_subsets)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        return model

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), str(path))


@torch.no_grad()
def predict_topk(model: nn.Module, features: torch.Tensor, k: int = 3):
    logits = model(features)
    probs = F.softmax(logits, dim=-1)
    topk = torch.topk(probs, k=k, dim=-1)
    return topk.indices, topk.values
