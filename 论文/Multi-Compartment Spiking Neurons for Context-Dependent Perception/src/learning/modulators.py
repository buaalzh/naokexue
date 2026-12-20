from __future__ import annotations

import math

import torch
from torch import nn


class ApicalFeedbackProjector(nn.Module):
    def __init__(
        self,
        output_dim: int,
        hidden_dims: list[int],
        mode: str = "fixed",
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.hidden_dims = hidden_dims
        self.mode = mode
        self.scale = scale

        self.feedback = nn.ParameterList()
        for hidden_dim in hidden_dims:
            weight = nn.Parameter(torch.empty(hidden_dim, output_dim), requires_grad=(mode == "learned"))
            nn.init.normal_(weight, mean=0.0, std=1.0 / math.sqrt(max(output_dim, 1)))
            self.feedback.append(weight)

    def project(self, error_signal: torch.Tensor, time_steps: int) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        batch_size = error_signal.shape[0]
        for weight in self.feedback:
            if self.mode == "none":
                projected = torch.zeros(batch_size, weight.shape[0], device=error_signal.device, dtype=error_signal.dtype)
            elif self.mode == "random":
                projected = torch.randn(
                    batch_size,
                    weight.shape[0],
                    device=error_signal.device,
                    dtype=error_signal.dtype,
                )
            else:
                projected = torch.matmul(error_signal, weight.t())
            outputs.append(self.scale * projected.unsqueeze(0).repeat(time_steps, 1, 1))
        return outputs
