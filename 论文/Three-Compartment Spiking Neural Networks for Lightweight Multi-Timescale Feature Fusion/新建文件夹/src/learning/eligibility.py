from __future__ import annotations

import torch
from torch import nn

from src.models.neurons.surrogate import surrogate_derivative


class EligibilityTraceModule(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        mode: str = "full",
        lambda_e: float = 0.9,
        lambda_c: float = 0.95,
        alpha_z: float = 1.0,
        alpha_a: float = 0.5,
        threshold: float = 1.0,
        gate_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.0),
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.mode = mode
        self.lambda_e = lambda_e
        self.lambda_c = lambda_c
        self.alpha_z = alpha_z
        self.alpha_a = alpha_a
        self.threshold = threshold
        self.register_buffer("gate_weights", torch.tensor(gate_weights, dtype=torch.float32))

    def gate(
        self,
        basal_t: torch.Tensor,
        apical_t: torch.Tensor,
        calcium_t: torch.Tensor,
    ) -> torch.Tensor:
        k1, k2, k3, k4 = self.gate_weights
        if self.mode == "pre_post":
            return torch.ones_like(basal_t)
        if self.mode == "pre_post_calcium":
            return torch.sigmoid(k3 * calcium_t + k4)
        if self.mode == "pre_post_basal_apical":
            return torch.sigmoid(k1 * basal_t + k2 * apical_t + k4)
        if self.mode == "full":
            return torch.sigmoid(k1 * basal_t + k2 * apical_t + k3 * calcium_t + k4)
        raise ValueError(f"Unsupported local rule mode: {self.mode}")

    def compute(
        self,
        pre_seq: torch.Tensor,
        soma_seq: torch.Tensor,
        spike_seq: torch.Tensor,
        basal_seq: torch.Tensor,
        apical_seq: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if pre_seq.ndim != 3:
            raise ValueError("Eligibility computation expects [T, B, D] inputs.")
        time_steps, batch_size, _ = pre_seq.shape
        calcium = torch.zeros(batch_size, self.hidden_dim, device=pre_seq.device, dtype=pre_seq.dtype)
        eligibility = torch.zeros(
            batch_size,
            self.hidden_dim,
            self.input_dim,
            device=pre_seq.device,
            dtype=pre_seq.dtype,
        )

        calcium_records = []
        eligibility_records = []
        gate_records = []
        surrogate_records = []

        for t in range(time_steps):
            calcium = self.lambda_c * calcium + self.alpha_z * spike_seq[t] + self.alpha_a * torch.sigmoid(apical_seq[t])
            gate_t = self.gate(basal_seq[t], apical_seq[t], calcium)
            surrogate_t = surrogate_derivative(soma_seq[t] - self.threshold)
            eligibility = (
                self.lambda_e * eligibility
                + pre_seq[t].unsqueeze(1) * surrogate_t.unsqueeze(-1) * gate_t.unsqueeze(-1)
            )

            calcium_records.append(calcium)
            eligibility_records.append(eligibility)
            gate_records.append(gate_t)
            surrogate_records.append(surrogate_t)

        return {
            "calcium": torch.stack(calcium_records, dim=0),
            "eligibility": torch.stack(eligibility_records, dim=0),
            "gate": torch.stack(gate_records, dim=0),
            "surrogate": torch.stack(surrogate_records, dim=0),
        }

    def compute_update(
        self,
        pre_seq: torch.Tensor,
        soma_seq: torch.Tensor,
        spike_seq: torch.Tensor,
        basal_seq: torch.Tensor,
        apical_seq: torch.Tensor,
        modulatory_seq: torch.Tensor,
        capture_trace: bool = False,
    ) -> dict[str, torch.Tensor]:
        if pre_seq.ndim != 3:
            raise ValueError("Eligibility computation expects [T, B, D] inputs.")
        time_steps, batch_size, _ = pre_seq.shape
        calcium = torch.zeros(batch_size, self.hidden_dim, device=pre_seq.device, dtype=pre_seq.dtype)
        eligibility = torch.zeros(
            batch_size,
            self.hidden_dim,
            self.input_dim,
            device=pre_seq.device,
            dtype=pre_seq.dtype,
        )
        update = torch.zeros(
            self.hidden_dim,
            self.input_dim,
            device=pre_seq.device,
            dtype=pre_seq.dtype,
        )

        calcium_records = []
        eligibility_records = []

        for t in range(time_steps):
            calcium = self.lambda_c * calcium + self.alpha_z * spike_seq[t] + self.alpha_a * torch.sigmoid(apical_seq[t])
            gate_t = self.gate(basal_seq[t], apical_seq[t], calcium)
            surrogate_t = surrogate_derivative(soma_seq[t] - self.threshold)
            eligibility = (
                self.lambda_e * eligibility
                + pre_seq[t].unsqueeze(1) * surrogate_t.unsqueeze(-1) * gate_t.unsqueeze(-1)
            )
            update = update + (modulatory_seq[t].unsqueeze(-1) * eligibility).mean(dim=0)

            if capture_trace:
                calcium_records.append(calcium[:1].detach().cpu())
                eligibility_records.append(eligibility[:1].detach().cpu())

        payload = {
            "update": update / max(time_steps, 1),
            "eligibility_norm": torch.tensor(float(eligibility.norm().item())),
        }
        if capture_trace:
            payload["calcium_trace"] = torch.stack(calcium_records, dim=0)
            payload["eligibility_trace"] = torch.stack(eligibility_records, dim=0)
        return payload
