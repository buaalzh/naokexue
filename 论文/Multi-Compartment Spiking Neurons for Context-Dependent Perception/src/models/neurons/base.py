from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import nn


class StatefulNeuronLayer(nn.Module, ABC):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        threshold: float = 1.0,
        detach_reset: bool = True,
        recurrent: bool = False,
        use_adaptation: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.threshold = threshold
        self.detach_reset = detach_reset
        self.recurrent = recurrent
        self.use_adaptation = use_adaptation
        self.state: dict[str, torch.Tensor | None] = {}

    @property
    def supports_apical(self) -> bool:
        return False

    @abstractmethod
    def initialize_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> None:
        ...

    @abstractmethod
    def step(
        self,
        input_t: torch.Tensor,
        apical_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ...

    def ensure_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> None:
        missing = any(value is None for value in self.state.values()) or not self.state
        if missing:
            self.initialize_state(batch_size=batch_size, device=device, dtype=dtype)
            return
        exemplar = next(iter(self.state.values()))
        if exemplar is None:
            self.initialize_state(batch_size=batch_size, device=device, dtype=dtype)
            return
        if exemplar.shape[0] != batch_size or exemplar.device != device or exemplar.dtype != dtype:
            self.initialize_state(batch_size=batch_size, device=device, dtype=dtype)

    def reset_state(self) -> None:
        for key in list(self.state.keys()):
            self.state[key] = None

    def detach_state(self) -> None:
        for key, value in self.state.items():
            if value is not None:
                self.state[key] = value.detach()

    def _stack_records(self, records: dict[str, list[torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {name: torch.stack(values, dim=0) for name, values in records.items() if values}

    def forward(
        self,
        inputs: torch.Tensor,
        modulatory: torch.Tensor | None = None,
        batch_first: bool = False,
        record: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if batch_first:
            inputs = inputs.transpose(0, 1)
            if modulatory is not None:
                modulatory = modulatory.transpose(0, 1)

        if inputs.ndim != 3:
            raise ValueError(f"Expected [T, B, D] input, got {tuple(inputs.shape)}")

        time_steps, batch_size, _ = inputs.shape
        self.ensure_state(batch_size=batch_size, device=inputs.device, dtype=inputs.dtype)

        spikes_over_time: list[torch.Tensor] = []
        records: dict[str, list[torch.Tensor]] = {
            "pre": [],
            "spike": [],
            "soma": [],
            "basal": [],
            "apical": [],
            "adaptation": [],
        }

        for step_idx in range(time_steps):
            apical_t = None if modulatory is None else modulatory[step_idx]
            spikes_t, trace_t = self.step(inputs[step_idx], apical_t=apical_t)
            spikes_over_time.append(spikes_t)
            if record:
                records["pre"].append(inputs[step_idx])
                for key in ("spike", "soma", "basal", "apical", "adaptation"):
                    records[key].append(trace_t[key])

        stacked_spikes = torch.stack(spikes_over_time, dim=0)
        cache = self._stack_records(records) if record else {}

        if batch_first:
            stacked_spikes = stacked_spikes.transpose(0, 1)
            cache = {
                name: value.transpose(0, 1) if value.ndim >= 3 else value
                for name, value in cache.items()
            }
        return stacked_spikes, cache

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, hidden_dim={self.hidden_dim}, "
            f"threshold={self.threshold}, recurrent={self.recurrent}"
        )
