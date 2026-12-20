from __future__ import annotations

import torch


class FastSigmoidSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.save_for_backward(input_tensor)
        ctx.scale = scale
        return (input_tensor >= 0).to(input_tensor.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (input_tensor,) = ctx.saved_tensors
        scale = ctx.scale
        grad = grad_output / (scale * input_tensor.abs() + 1.0).pow(2)
        return grad, None


def spike_fn(input_tensor: torch.Tensor, scale: float = 10.0) -> torch.Tensor:
    return FastSigmoidSpike.apply(input_tensor, scale)


def surrogate_derivative(input_tensor: torch.Tensor, scale: float = 10.0) -> torch.Tensor:
    return 1.0 / (scale * input_tensor.abs() + 1.0).pow(2)
