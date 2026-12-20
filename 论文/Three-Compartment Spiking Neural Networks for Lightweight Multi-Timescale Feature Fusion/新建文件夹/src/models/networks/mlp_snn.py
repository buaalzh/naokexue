from __future__ import annotations

from src.models.networks.base import BaseCompartmentalNetwork


class MLPSNN(BaseCompartmentalNetwork):
    def _build_core(self) -> None:
        self.encoder_output_dim = int(self.model_cfg.get("input_dim", self.data_info["input_dim"]))

    def encode_inputs(self, inputs):
        if inputs.ndim == 3:
            return inputs
        if inputs.ndim == 5:
            time_steps, batch_size = inputs.shape[:2]
            return inputs.reshape(time_steps, batch_size, -1)
        raise ValueError(f"Unexpected input shape for MLPSNN: {tuple(inputs.shape)}")
