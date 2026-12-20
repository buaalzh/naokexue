from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.models.neurons.base import StatefulNeuronLayer
from src.models.neurons.surrogate import spike_fn


class ThreeCompartmentSpikingLayer(StatefulNeuronLayer):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        threshold: float = 1.0,
        detach_reset: bool = True,
        recurrent: bool = True,
        use_adaptation: bool = True,
        lambda_b: float = 0.9,
        lambda_a: float = 0.92,
        lambda_s: float = 0.9,
        lambda_adp: float = 0.95,
        beta_adp: float = 0.2,
        g_b: float = 1.0,
        g_a: float = 0.6,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            threshold=threshold,
            detach_reset=detach_reset,
            recurrent=recurrent,
            use_adaptation=use_adaptation,
        )
        self.lambda_b = lambda_b
        self.lambda_a = lambda_a
        self.lambda_s = lambda_s
        self.lambda_adp = lambda_adp
        self.beta_adp = beta_adp
        self.g_b = g_b
        self.g_a = g_a
        self.weight_b = nn.Parameter(torch.empty(hidden_dim, input_dim))
        self.bias_b = nn.Parameter(torch.zeros(hidden_dim))
        self.bias_a = nn.Parameter(torch.zeros(hidden_dim))
        self.bias_s = nn.Parameter(torch.zeros(hidden_dim))
        self.weight_rec = nn.Parameter(torch.empty(hidden_dim, hidden_dim)) if recurrent else None
        self.reset_parameters()

    @property
    def supports_apical(self) -> bool:
        return True

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight_b, a=5**0.5)
        if self.weight_rec is not None:
            nn.init.orthogonal_(self.weight_rec)

    def initialize_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> None:
        zeros = torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        self.state = {
            "basal": zeros.clone(),
            "apical": zeros.clone(),
            "soma": zeros.clone(),
            "spike": zeros.clone(),
            "adaptation": zeros.clone(),
        }

    def step(
        self,
        input_t: torch.Tensor,
        apical_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        prev_basal = self.state["basal"]
        prev_apical = self.state["apical"]
        prev_soma = self.state["soma"]
        prev_spike = self.state["spike"]
        prev_adaptation = self.state["adaptation"]
        assert (
            prev_basal is not None
            and prev_apical is not None
            and prev_soma is not None
            and prev_spike is not None
            and prev_adaptation is not None
        )

        feedforward = F.linear(input_t, self.weight_b, self.bias_b)
        recurrent = 0.0 if self.weight_rec is None else F.linear(prev_spike, self.weight_rec)
        basal = self.lambda_b * prev_basal + feedforward + recurrent

        apical_drive = torch.zeros_like(basal) if apical_t is None else apical_t
        apical = self.lambda_a * prev_apical + apical_drive + self.bias_a

        adaptation = (
            self.lambda_adp * prev_adaptation + prev_spike
            if self.use_adaptation
            else torch.zeros_like(prev_adaptation)
        )

        soma_pre_reset = (
            self.lambda_s * prev_soma
            + self.g_b * basal
            + self.g_a * torch.tanh(apical)
            - self.beta_adp * adaptation
            + self.bias_s
        )
        spikes = spike_fn(soma_pre_reset - self.threshold)
        reset_gate = spikes.detach() if self.detach_reset else spikes
        soma = soma_pre_reset * (1.0 - reset_gate)

        self.state["basal"] = basal
        self.state["apical"] = apical
        self.state["soma"] = soma
        self.state["spike"] = spikes
        self.state["adaptation"] = adaptation

        traces = {
            "spike": spikes,
            "soma": soma_pre_reset,
            "basal": basal,
            "apical": apical,
            "adaptation": adaptation,
        }
        return spikes, traces
