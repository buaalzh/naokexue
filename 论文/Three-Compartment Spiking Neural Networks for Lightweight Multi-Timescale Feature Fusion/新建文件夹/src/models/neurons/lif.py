from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.models.neurons.base import StatefulNeuronLayer
from src.models.neurons.surrogate import spike_fn


class SingleCompartmentLIFLayer(StatefulNeuronLayer):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        threshold: float = 1.0,
        detach_reset: bool = True,
        recurrent: bool = False,
        use_adaptation: bool = True,
        lambda_mem: float = 0.9,
        lambda_adp: float = 0.95,
        beta_adp: float = 0.2,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            threshold=threshold,
            detach_reset=detach_reset,
            recurrent=recurrent,
            use_adaptation=use_adaptation,
        )
        self.lambda_mem = lambda_mem
        self.lambda_adp = lambda_adp
        self.beta_adp = beta_adp
        self.weight_in = nn.Parameter(torch.empty(hidden_dim, input_dim))
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        self.weight_rec = nn.Parameter(torch.empty(hidden_dim, hidden_dim)) if recurrent else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight_in, a=5**0.5)
        if self.weight_rec is not None:
            nn.init.orthogonal_(self.weight_rec)

    def initialize_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> None:
        zeros = torch.zeros(batch_size, self.hidden_dim, device=device, dtype=dtype)
        self.state = {"mem": zeros.clone(), "spike": zeros.clone(), "adaptation": zeros.clone()}

    def step(
        self,
        input_t: torch.Tensor,
        apical_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del apical_t
        prev_mem = self.state["mem"]
        prev_spike = self.state["spike"]
        prev_adaptation = self.state["adaptation"]
        assert prev_mem is not None and prev_spike is not None and prev_adaptation is not None

        input_drive = F.linear(input_t, self.weight_in, self.bias)
        rec_drive = 0.0 if self.weight_rec is None else F.linear(prev_spike, self.weight_rec)

        adaptation = (
            self.lambda_adp * prev_adaptation + prev_spike
            if self.use_adaptation
            else torch.zeros_like(prev_adaptation)
        )
        soma_pre_reset = self.lambda_mem * prev_mem + input_drive + rec_drive - self.beta_adp * adaptation
        spikes = spike_fn(soma_pre_reset - self.threshold)
        reset_gate = spikes.detach() if self.detach_reset else spikes
        soma = soma_pre_reset * (1.0 - reset_gate)

        self.state["mem"] = soma
        self.state["spike"] = spikes
        self.state["adaptation"] = adaptation

        traces = {
            "spike": spikes,
            "soma": soma_pre_reset,
            "basal": soma_pre_reset,
            "apical": torch.zeros_like(soma_pre_reset),
            "adaptation": adaptation,
        }
        return spikes, traces
