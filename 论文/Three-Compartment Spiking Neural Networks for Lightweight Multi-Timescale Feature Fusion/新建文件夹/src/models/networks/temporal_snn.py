from __future__ import annotations

from src.models.networks.base import BaseCompartmentalNetwork


class TemporalSNN(BaseCompartmentalNetwork):
    def _build_core(self) -> None:
        self.encoder_output_dim = int(self.model_cfg.get("input_dim", self.data_info["input_dim"]))

    def encode_inputs(self, inputs):
        if inputs.ndim != 3:
            raise ValueError(f"TemporalSNN expects [T, B, D], got {tuple(inputs.shape)}")
        return inputs
