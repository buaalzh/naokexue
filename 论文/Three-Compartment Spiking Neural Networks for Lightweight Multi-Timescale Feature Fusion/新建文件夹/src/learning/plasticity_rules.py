from __future__ import annotations

import torch


def get_feedforward_weight(layer) -> torch.nn.Parameter:
    if hasattr(layer, "weight_b"):
        return layer.weight_b
    if hasattr(layer, "weight_in"):
        return layer.weight_in
    raise AttributeError(f"Layer {layer.__class__.__name__} does not expose a feedforward weight.")


class ThreeFactorPlasticityRule:
    def __init__(self, local_lr: float = 0.01, weight_decay: float = 0.0, clip_update: float | None = 0.1) -> None:
        self.local_lr = local_lr
        self.weight_decay = weight_decay
        self.clip_update = clip_update

    def compute_update(
        self,
        eligibility_seq: torch.Tensor,
        modulatory_seq: torch.Tensor,
    ) -> torch.Tensor:
        update = (modulatory_seq.unsqueeze(-1) * eligibility_seq).mean(dim=(0, 1))
        if self.clip_update is not None:
            update = update.clamp(min=-self.clip_update, max=self.clip_update)
        return update

    def apply(self, layer, update: torch.Tensor) -> float:
        weight = get_feedforward_weight(layer)
        with torch.no_grad():
            if self.weight_decay > 0:
                weight.mul_(1.0 - self.local_lr * self.weight_decay)
            weight.add_(-self.local_lr * update)
            return float(update.norm().item())
