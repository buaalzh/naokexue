from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch


def _flatten_time_batch(inputs: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    if inputs.ndim < 3:
        raise ValueError(f"Expected sequence input with at least 3 dims, got {tuple(inputs.shape)}")
    flat = inputs.reshape(inputs.shape[0], inputs.shape[1], -1)
    return flat, tuple(inputs.shape[2:])


def _restore_tail(flat: torch.Tensor, tail_shape: tuple[int, ...]) -> torch.Tensor:
    return flat.reshape(flat.shape[0], flat.shape[1], *tail_shape)


def apply_input_noise(inputs: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return inputs
    noisy = inputs + sigma * torch.randn_like(inputs)
    return noisy.clamp(0.0, 1.0)


def apply_event_dropout(inputs: torch.Tensor, drop_prob: float) -> torch.Tensor:
    if drop_prob <= 0:
        return inputs
    active = inputs > 0
    keep_mask = torch.ones_like(inputs)
    sampled = (torch.rand_like(inputs) > drop_prob).to(inputs.dtype)
    keep_mask = torch.where(active, sampled, keep_mask)
    return inputs * keep_mask


def apply_temporal_jitter(inputs: torch.Tensor, max_jitter: int) -> torch.Tensor:
    if max_jitter <= 0:
        return inputs
    flat, tail_shape = _flatten_time_batch(inputs)
    time_steps, batch_size, feature_dim = flat.shape
    output = torch.zeros_like(flat)
    nz = (flat > 0).nonzero(as_tuple=False)
    if nz.numel() == 0:
        return inputs.clone()
    offsets = torch.randint(
        low=-max_jitter,
        high=max_jitter + 1,
        size=(nz.shape[0],),
        device=flat.device,
    )
    shifted_time = (nz[:, 0] + offsets).clamp(0, time_steps - 1)
    output.index_put_(
        (shifted_time, nz[:, 1], nz[:, 2]),
        flat[nz[:, 0], nz[:, 1], nz[:, 2]],
        accumulate=True,
    )
    return _restore_tail(output.clamp(max=1.0), tail_shape)


def apply_perturbation(inputs: torch.Tensor, perturbation: str, strength: float) -> torch.Tensor:
    perturbation = perturbation.lower()
    if perturbation == "clean":
        return inputs
    if perturbation == "input_noise":
        return apply_input_noise(inputs, sigma=float(strength))
    if perturbation == "event_dropout":
        return apply_event_dropout(inputs, drop_prob=float(strength))
    if perturbation == "temporal_jitter":
        return apply_temporal_jitter(inputs, max_jitter=int(round(strength)))
    raise ValueError(f"Unsupported input perturbation: {perturbation}")


@contextmanager
def perturb_model_weights(model: torch.nn.Module, perturbation: str, strength: float) -> Iterator[None]:
    perturbation = perturbation.lower()
    if perturbation == "clean":
        yield
        return

    original: dict[str, torch.Tensor] = {}
    for name, parameter in model.named_parameters():
        if not torch.is_floating_point(parameter):
            continue
        original[name] = parameter.detach().clone()

    with torch.no_grad():
        if perturbation == "weight_noise":
            for _, parameter in model.named_parameters():
                if torch.is_floating_point(parameter):
                    parameter.add_(float(strength) * torch.randn_like(parameter))
        elif perturbation == "quantization":
            bits = max(int(round(strength)), 2)
            levels = 2 ** bits - 1
            for _, parameter in model.named_parameters():
                if not torch.is_floating_point(parameter):
                    continue
                scale = parameter.detach().abs().max().item()
                if scale <= 1e-8:
                    continue
                normalized = (parameter / scale).clamp(-1.0, 1.0)
                quantized = torch.round((normalized + 1.0) * 0.5 * levels) / levels
                parameter.copy_((quantized * 2.0 - 1.0) * scale)
        else:
            raise ValueError(f"Unsupported model perturbation: {perturbation}")

    try:
        yield
    finally:
        with torch.no_grad():
            named_params = dict(model.named_parameters())
            for name, value in original.items():
                named_params[name].copy_(value)
