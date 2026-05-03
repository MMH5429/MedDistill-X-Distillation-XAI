"""DINOv2 teacher wrapper (frozen) + linear probe head."""
from __future__ import annotations

import torch
import torch.nn as nn


def load_dinov2(name: str = "dinov2_vits14") -> nn.Module:
    """Load a frozen DINOv2 backbone via torch.hub. Returns CLS-token features."""
    model = torch.hub.load("facebookresearch/dinov2", name)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return model


@torch.no_grad()
def dinov2_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Forward DINOv2 and return the CLS embedding (B, D)."""
    return model(x)


class LinearHead(nn.Module):
    """Linear probe head over a (B, D) feature vector."""
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)
