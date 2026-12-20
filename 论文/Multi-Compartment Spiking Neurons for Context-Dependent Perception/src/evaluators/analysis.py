from __future__ import annotations

from typing import Any

import torch


def summarize_activity(
    aux: dict[str, Any],
    modulatory,
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, float]:
    layer_caches = aux.get("layer_caches", [])
    if not layer_caches:
        return {
            "spike_rate": 0.0,
            "energy_proxy": 0.0,
            "modulation_mean": 0.0,
            "modulation_error_corr": 0.0,
        }

    spike_rates = []
    energies = []
    for cache in layer_caches:
        if not cache:
            continue
        spikes = cache["spike"]
        spike_rates.append(float(spikes.mean().item()))
        energies.append(float(spikes.sum(dim=(0, 2)).mean().item()))

    modulation_mean = 0.0
    modulation_error_corr = 0.0
    if modulatory:
        per_sample_mod = torch.stack([m.abs().mean(dim=(0, 2)) for m in modulatory]).mean(dim=0)
        probs = torch.softmax(logits.detach(), dim=-1)
        one_hot = torch.nn.functional.one_hot(targets, num_classes=logits.shape[-1]).float()
        error_norm = (probs - one_hot).pow(2).sum(dim=-1).sqrt()
        modulation_mean = float(per_sample_mod.mean().item())
        if per_sample_mod.numel() > 1:
            stacked = torch.stack([per_sample_mod, error_norm], dim=0)
            corr = torch.corrcoef(stacked)[0, 1]
            if torch.isfinite(corr):
                modulation_error_corr = float(corr.item())

    return {
        "spike_rate": sum(spike_rates) / max(len(spike_rates), 1),
        "energy_proxy": sum(energies) / max(len(energies), 1),
        "modulation_mean": modulation_mean,
        "modulation_error_corr": modulation_error_corr,
    }


def build_dynamics_payload(
    aux: dict[str, Any],
    modulatory,
    targets: torch.Tensor,
    num_examples: int = 1,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"targets": targets[:num_examples].detach().cpu()}
    layer_payloads = []
    for layer_index, cache in enumerate(aux.get("layer_caches", [])):
        if not cache:
            continue
        layer_payload = {"layer_index": layer_index}
        for key in ("soma", "basal", "apical", "spike", "pre"):
            if key in cache:
                layer_payload[key] = cache[key][:, :num_examples].detach().cpu()
        layer_payloads.append(layer_payload)
    payload["layers"] = layer_payloads
    if modulatory:
        payload["modulatory"] = [m[:, :num_examples].detach().cpu() for m in modulatory]
    if "trace_analysis" in aux:
        payload["trace_analysis"] = aux["trace_analysis"]
    return payload
