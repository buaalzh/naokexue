from __future__ import annotations

import torch
from torch import nn


class VoltageReadout(nn.Module):
    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(input_dim, num_classes)

    def forward(self, feature_seq: torch.Tensor, state_seq: torch.Tensor | None = None) -> torch.Tensor:
        reference = feature_seq if state_seq is None else state_seq
        pooled = reference.mean(dim=0)
        return self.classifier(pooled)
