from __future__ import annotations

import torch


def confusion_matrix(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for pred, target in zip(preds.view(-1), targets.view(-1)):
        matrix[target.long(), pred.long()] += 1
    return matrix


def sparsity_from_spikes(spike_tensor: torch.Tensor) -> float:
    return float((spike_tensor == 0).float().mean().item())
