from __future__ import annotations

import torch
from torch import nn

from src.models.networks.base import BaseCompartmentalNetwork


class DeepCNNSNN(BaseCompartmentalNetwork):
    def _build_core(self) -> None:
        input_shape = tuple(self.model_cfg.get("input_shape", self.data_info["input_shape"]))
        stem_channels = list(self.model_cfg.get("stem_channels", [32, 64, 128]))
        channels = [input_shape[0], *stem_channels]
        layers = []
        for in_ch, out_ch in zip(channels[:-1], channels[1:]):
            layers.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.SiLU(),
                    nn.AvgPool2d(kernel_size=2, stride=2),
                ]
            )
        self.stem = nn.Sequential(*layers)
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            self.encoder_output_dim = int(self.stem(dummy).flatten(start_dim=1).shape[-1])

    def encode_inputs(self, inputs):
        if inputs.ndim != 5:
            raise ValueError(f"DeepCNNSNN expects [T, B, C, H, W], got {tuple(inputs.shape)}")
        time_steps, batch_size = inputs.shape[:2]
        flat_inputs = inputs.reshape(time_steps * batch_size, *inputs.shape[2:])
        encoded = self.stem(flat_inputs).flatten(start_dim=1)
        return encoded.reshape(time_steps, batch_size, -1)
