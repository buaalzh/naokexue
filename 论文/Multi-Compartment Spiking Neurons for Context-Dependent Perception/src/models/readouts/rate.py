from __future__ import annotations

import torch
from torch import nn


class RateReadout(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(input_dim, num_classes)

    def forward(self, feature_seq: torch.Tensor, state_seq: torch.Tensor | None = None) -> torch.Tensor:
        del state_seq
        pooled = feature_seq.mean(dim=0)
        return self.classifier(pooled)
