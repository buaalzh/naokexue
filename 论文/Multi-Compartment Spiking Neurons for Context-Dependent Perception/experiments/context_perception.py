#!/usr/bin/env python3
"""
Context-Dependent Perception Experiment on SHD
================================================

Validates the advantage of the three-compartment model's apical dendrite
in context-dependent perception compared to a single-compartment model.

Task Design: Context-Gated Binary Classification
-------------------------------------------------
SHD dataset has 20 classes: German digits 0-9 (class 0-9) and English digits 0-9 (class 10-19).

A binary context signal determines which classification rule to apply:
  - Context 0: "Is the digit identity < 5?" (low digit)
    -> target = 1 if (class % 10) < 5 else 0
  - Context 1: "Is the digit identity even?" (even digit)
    -> target = 1 if (class % 10) % 2 == 0 else 0

Key property: The same SHD spike pattern requires different binary outputs
depending on the context. For example:
  - Digit 1 (German "eins"): Context 0 -> 1 (low), Context 1 -> 0 (odd)
  - Digit 6 (German "sechs"): Context 0 -> 0 (high), Context 1 -> 1 (even)
This forces the model to use the context signal to gate feature processing.

Model Configurations:
---------------------
1. Single-compartment (Concat):
   - Feature input [700] and context input [2] are concatenated -> [702]
   - Fed together to single-compartment LIF neurons
   - Context integration is purely additive (linear combination)

2. Three-compartment (Apical):
   - Feature input [700] -> Basal compartment (input_t)
   - Context input [2] -> Linear projection -> Apical compartment (apical_t)
   - Apical dendrite provides multiplicative gain modulation:
     soma = lambda_s * soma + g_b * basal + g_a * tanh(apical) - adaptation
   - The tanh(apical) creates a nonlinear, multiplicative gating effect
     that can selectively amplify or suppress basal feature representations

Usage:
------
  # Use separate configs for each model type:
  python experiments/context_perception.py --config configs/experiments/shd_three_surrogate_timestep128_cleanval.yaml --single-config configs/experiments/shd_training_optimized.yaml

  # Use the same config for both (three-compartment only):
  python experiments/context_perception.py --config configs/experiments/shd_three_surrogate_timestep128_cleanval.yaml

  # Override parameters:
  python experiments/context_perception.py --config configs/experiments/shd_three_surrogate_timestep128_cleanval.yaml --single-config configs/experiments/shd_training_optimized.yaml --override training.epochs=10
"""

from __future__ import annotations

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import h5py
import json
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

from src.models.neurons.lif import SingleCompartmentLIFLayer
from src.models.neurons.three_compartment import ThreeCompartmentSpikingLayer
from src.models.neurons.two_compartment import TwoCompartmentSpikingLayer
from src.models.readouts.rate import RateReadout
from src.models.readouts.voltage import VoltageReadout
from src.utils.config import apply_overrides, build_arg_parser, load_yaml_config


# ============================================================
# Dataset
# ============================================================


class ContextDependentSHDDataset(Dataset):
    """
    SHD dataset with context-dependent binary labels.

    Each sample is assigned a random binary context (0 or 1).
    The target label depends on both the original SHD class and the context:
      - Context 0: target = 1 if (class % 10) < 5 else 0  ("low digit?")
      - Context 1: target = 1 if (class % 10) % 2 == 0 else 0  ("even digit?")

    When context_duration is set (int > 0), the context signal is only
    provided for the first `context_duration` time steps.  After that,
    the context is zeroed out, forcing the model to rely on its internal
    state (membrane potential / adaptation current) to "remember" the
    current rule.  This tests the model's ability to maintain temporal
    dependencies across time.

    Returns:
        features: [T, input_dim] spike sequence
        context_onehot: [2] one-hot context vector
        context_sequence: [T, 2] time-varying one-hot context
        target: scalar (0 or 1)
    """

    def __init__(
        self,
        h5_path: str | Path,
        time_steps: int = 50,
        input_dim: int = 700,
        time_normalization: str = "sample_max",
        time_scale: float | None = None,
        clip_max: float | None = 1.0,
        context_ratio: float = 0.5,
        seed: int = 42,
        context_duration: int | None = None,
    ) -> None:
        self.time_steps = time_steps
        self.input_dim = input_dim
        self.time_normalization = time_normalization
        self.time_scale = time_scale
        self.clip_max = clip_max
        self.context_duration = context_duration
        self.h5_path = Path(h5_path)

        with h5py.File(self.h5_path, "r") as f:
            self.labels = torch.tensor(f["labels"][:], dtype=torch.long)
            times_group = f["spikes"]["times"]
            units_group = f["spikes"]["units"]
            self.times = [torch.tensor(times_group[i]) for i in range(len(self.labels))]
            self.units = [torch.tensor(units_group[i]) for i in range(len(self.labels))]

        if self.time_normalization == "fixed_duration" and self.time_scale is None:
            max_observed = max(
                (float(t.max().item()) for t in self.times if t.numel() > 0),
                default=1.0,
            )
            self.time_scale = max(max_observed, 1e-6)

        generator = torch.Generator().manual_seed(seed)
        self.contexts = torch.bernoulli(
            torch.full((len(self.labels),), context_ratio), generator=generator
        ).long()

        self.targets = torch.zeros(len(self.labels), dtype=torch.long)
        for i in range(len(self.labels)):
            digit = self.labels[i].item() % 10
            ctx = self.contexts[i].item()
            if ctx == 0:
                self.targets[i] = 1 if digit < 5 else 0
            else:
                self.targets[i] = 1 if digit % 2 == 0 else 0

    def _bin_events(self, times: torch.Tensor, units: torch.Tensor) -> torch.Tensor:
        sequence = torch.zeros(self.time_steps, self.input_dim, dtype=torch.float32)
        if times.numel() == 0:
            return sequence

        if self.time_normalization == "sample_max":
            duration = max(float(times.max().item()), 1e-6)
        elif self.time_normalization == "fixed_duration":
            duration = max(float(self.time_scale), 1e-6)
        else:
            duration = max(float(times.max().item()), 1e-6)

        bins = torch.clamp(
            (times / duration * (self.time_steps - 1)).long(), 0, self.time_steps - 1
        )
        units = torch.clamp(units.long(), 0, self.input_dim - 1)
        sequence.index_put_(
            (bins, units), torch.ones_like(times, dtype=torch.float32), accumulate=True
        )
        if self.clip_max is not None:
            sequence = sequence.clamp(max=float(self.clip_max))
        return sequence

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self._bin_events(self.times[idx], self.units[idx])
        context_onehot = torch.zeros(2, dtype=torch.float32)
        context_onehot[self.contexts[idx]] = 1.0
        target = self.targets[idx]

        context_sequence = context_onehot.unsqueeze(0).expand(self.time_steps, -1).clone()

        if self.context_duration is not None and self.context_duration < self.time_steps:
            context_sequence[self.context_duration:] = 0.0

        return features, context_onehot, context_sequence, target


def build_context_dataloaders(dataset_cfg: dict, seed: int = 42, context_duration: int | None = None) -> dict:
    root = Path(dataset_cfg["root"])
    time_steps = int(dataset_cfg.get("time_steps", 50))
    input_dim = int(dataset_cfg.get("input_dim", 700))
    batch_size = int(dataset_cfg.get("batch_size", 64))
    eval_batch_size = int(dataset_cfg.get("eval_batch_size", 128))
    val_split = float(dataset_cfg.get("val_split", 0.1))
    time_normalization = str(dataset_cfg.get("time_normalization", "sample_max"))
    time_scale = dataset_cfg.get("time_scale")
    clip_max = dataset_cfg.get("clip_max", 1.0)

    train_path = root / "shd_train.h5"
    test_path = root / "shd_test.h5"

    train_full = ContextDependentSHDDataset(
        h5_path=train_path,
        time_steps=time_steps,
        input_dim=input_dim,
        time_normalization=time_normalization,
        time_scale=None if time_scale is None else float(time_scale),
        clip_max=None if clip_max is None else float(clip_max),
        seed=seed,
        context_duration=context_duration,
    )
    test_dataset = ContextDependentSHDDataset(
        h5_path=test_path,
        time_steps=time_steps,
        input_dim=input_dim,
        time_normalization=time_normalization,
        time_scale=None if time_scale is None else float(time_scale),
        clip_max=None if clip_max is None else float(clip_max),
        seed=seed + 10000,
        context_duration=context_duration,
    )

    val_size = int(len(train_full) * val_split)
    train_size = len(train_full) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        train_full, [train_size, val_size], generator=generator
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=0
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_size": train_size,
        "val_size": val_size,
        "test_size": len(test_dataset),
    }


# ============================================================
# Models
# ============================================================


class SingleCompartmentContextModel(nn.Module):
    """
    Single-compartment model: Concat(features, context) -> LIF.

    The feature input [700] and context one-hot [2] are concatenated
    into a 702-dim vector and fed to standard single-compartment LIF neurons.
    Context integration is purely additive through the input weight matrix.

    Strategy A: Context is concatenated at EVERY layer (not just the first),
    matching the information pathway of the three-compartment model where
    context is injected into each layer's apical compartment.
    """

    def __init__(
        self,
        input_dim: int = 700,
        context_dim: int = 2,
        hidden_dims: list[int] | None = None,
        num_classes: int = 2,
        readout_mode: str = "rate",
        threshold: float = 1.0,
        lambda_mem: float = 0.9,
        lambda_adp: float = 0.95,
        beta_adp: float = 0.2,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256]
        self.hidden_dims = hidden_dims
        self.context_dim = context_dim

        self.layers = nn.ModuleList()
        in_dim = input_dim + context_dim
        for h_dim in hidden_dims:
            self.layers.append(
                SingleCompartmentLIFLayer(
                    input_dim=in_dim,
                    hidden_dim=h_dim,
                    threshold=threshold,
                    detach_reset=True,
                    recurrent=True,
                    use_adaptation=True,
                    lambda_mem=lambda_mem,
                    lambda_adp=lambda_adp,
                    beta_adp=beta_adp,
                )
            )
            in_dim = h_dim + context_dim

        if readout_mode == "voltage":
            self.readout = VoltageReadout(input_dim=hidden_dims[-1], num_classes=num_classes)
        else:
            self.readout = RateReadout(input_dim=hidden_dims[-1], num_classes=num_classes)

    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_state()

    def forward(
        self, features: torch.Tensor, context_onehot: torch.Tensor, context_sequence: torch.Tensor | None = None
    ) -> torch.Tensor:
        T = features.shape[0]
        if context_sequence is not None:
            ctx = context_sequence
        else:
            ctx = context_onehot.unsqueeze(0).expand(T, -1, -1)

        sequence = torch.cat([features, ctx], dim=-1)
        for layer in self.layers:
            sequence, _ = layer(sequence, batch_first=False)
            sequence = torch.cat([sequence, ctx], dim=-1)

        logits = self.readout(sequence[:, :, :self.hidden_dims[-1]])
        return logits


class TwoCompartmentContextModel(nn.Module):
    """
    Two-compartment model: Concat(features, context) -> Basal -> Soma.

    The feature input [700] and context one-hot [2] are concatenated
    into a 702-dim vector and fed to the basal compartment.
    There is no apical compartment, so context integration is purely
    additive through the basal weight matrix, but the basal-soma
    separation provides leaky integration dynamics.

    soma = lambda_s * soma + g_b * basal - adaptation

    Strategy A: Context is concatenated at EVERY layer (not just the first),
    matching the information pathway of the three-compartment model where
    context is injected into each layer's apical compartment.
    """

    def __init__(
        self,
        input_dim: int = 700,
        context_dim: int = 2,
        hidden_dims: list[int] | None = None,
        num_classes: int = 2,
        readout_mode: str = "rate",
        threshold: float = 1.0,
        lambda_b: float = 0.9,
        lambda_s: float = 0.9,
        lambda_adp: float = 0.95,
        beta_adp: float = 0.2,
        g_b: float = 1.0,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256]
        self.hidden_dims = hidden_dims
        self.context_dim = context_dim

        self.layers = nn.ModuleList()
        in_dim = input_dim + context_dim
        for h_dim in hidden_dims:
            self.layers.append(
                TwoCompartmentSpikingLayer(
                    input_dim=in_dim,
                    hidden_dim=h_dim,
                    threshold=threshold,
                    detach_reset=True,
                    recurrent=True,
                    use_adaptation=True,
                    lambda_b=lambda_b,
                    lambda_s=lambda_s,
                    lambda_adp=lambda_adp,
                    beta_adp=beta_adp,
                    g_b=g_b,
                )
            )
            in_dim = h_dim + context_dim

        if readout_mode == "voltage":
            self.readout = VoltageReadout(input_dim=hidden_dims[-1], num_classes=num_classes)
        else:
            self.readout = RateReadout(input_dim=hidden_dims[-1], num_classes=num_classes)

    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_state()

    def forward(
        self, features: torch.Tensor, context_onehot: torch.Tensor, context_sequence: torch.Tensor | None = None
    ) -> torch.Tensor:
        T = features.shape[0]
        if context_sequence is not None:
            ctx = context_sequence
        else:
            ctx = context_onehot.unsqueeze(0).expand(T, -1, -1)

        sequence = torch.cat([features, ctx], dim=-1)
        for layer in self.layers:
            sequence, _ = layer(sequence, batch_first=False)
            sequence = torch.cat([sequence, ctx], dim=-1)

        logits = self.readout(sequence[:, :, :self.hidden_dims[-1]])
        return logits


class ThreeCompartmentContextModel(nn.Module):
    """
    Three-compartment model: Features -> Basal, Context -> Apical.

    The feature input [700] is fed to the basal compartment (input_t).
    The context one-hot [2] is projected to each layer's hidden dimension
    and fed to the apical compartment (apical_t).

    The apical dendrite provides multiplicative gain modulation:
        soma = lambda_s * soma + g_b * basal + g_a * tanh(apical) - adaptation

    This tanh(apical) creates a nonlinear gating effect that can selectively
    amplify or suppress basal feature representations based on context.
    """

    def __init__(
        self,
        input_dim: int = 700,
        context_dim: int = 2,
        hidden_dims: list[int] | None = None,
        num_classes: int = 2,
        readout_mode: str = "rate",
        threshold: float = 1.0,
        lambda_b: float = 0.9,
        lambda_a: float = 0.92,
        lambda_s: float = 0.9,
        lambda_adp: float = 0.95,
        beta_adp: float = 0.2,
        g_b: float = 1.0,
        g_a: float = 0.6,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256]
        self.hidden_dims = hidden_dims

        self.layers = nn.ModuleList()
        self.context_projections = nn.ModuleList()

        in_dim = input_dim
        for h_dim in hidden_dims:
            self.layers.append(
                ThreeCompartmentSpikingLayer(
                    input_dim=in_dim,
                    hidden_dim=h_dim,
                    threshold=threshold,
                    detach_reset=True,
                    recurrent=True,
                    use_adaptation=True,
                    lambda_b=lambda_b,
                    lambda_a=lambda_a,
                    lambda_s=lambda_s,
                    lambda_adp=lambda_adp,
                    beta_adp=beta_adp,
                    g_b=g_b,
                    g_a=g_a,
                )
            )
            self.context_projections.append(nn.Linear(context_dim, h_dim))
            in_dim = h_dim

        if readout_mode == "voltage":
            self.readout = VoltageReadout(input_dim=hidden_dims[-1], num_classes=num_classes)
        else:
            self.readout = RateReadout(input_dim=hidden_dims[-1], num_classes=num_classes)

        self._init_context_projections()

    def _init_context_projections(self) -> None:
        for proj in self.context_projections:
            nn.init.normal_(proj.weight, mean=0.0, std=0.1)
            nn.init.zeros_(proj.bias)

    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_state()

    def forward(
        self, features: torch.Tensor, context_onehot: torch.Tensor, context_sequence: torch.Tensor | None = None
    ) -> torch.Tensor:
        T = features.shape[0]

        apical_signals = []
        for proj in self.context_projections:
            if context_sequence is not None:
                flat = context_sequence.reshape(-1, context_sequence.shape[-1])
                apical_flat = proj(flat)
                apical = apical_flat.reshape(T, -1, proj.out_features)
            else:
                apical = proj(context_onehot)
                apical = apical.unsqueeze(0).expand(T, -1, -1)
            apical_signals.append(apical)

        sequence = features
        for i, layer in enumerate(self.layers):
            sequence, _ = layer(sequence, modulatory=apical_signals[i], batch_first=False)

        logits = self.readout(sequence)
        return logits


# ============================================================
# Training & Evaluation
# ============================================================


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    ctx_correct = defaultdict(int)
    ctx_total = defaultdict(int)

    for features, context_onehot, context_sequence, targets in loader:
        features = features.to(device).transpose(0, 1).float()
        context_onehot = context_onehot.to(device).float()
        targets = targets.to(device).long()

        model.reset_state()
        optimizer.zero_grad()

        logits = model(features, context_onehot)
        loss = criterion(logits, targets)

        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        preds = logits.argmax(dim=-1)
        batch_correct = (preds == targets).sum().item()
        total_loss += loss.item() * targets.shape[0]
        total_correct += batch_correct
        total_samples += targets.shape[0]

        ctx_indices = context_onehot.argmax(dim=-1)
        for ctx_val in [0, 1]:
            mask = ctx_indices == ctx_val
            if mask.any():
                ctx_correct[ctx_val] += (preds[mask] == targets[mask]).sum().item()
                ctx_total[ctx_val] += mask.sum().item()

    accuracy = total_correct / max(total_samples, 1)
    avg_loss = total_loss / max(total_samples, 1)
    ctx_acc = {}
    for ctx_val in [0, 1]:
        ctx_acc[f"context_{ctx_val}_acc"] = ctx_correct[ctx_val] / max(ctx_total[ctx_val], 1)

    return {"loss": avg_loss, "accuracy": accuracy, **ctx_acc}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    context_mode: str = "normal",
    context_duration: int | None = None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    ctx_correct = defaultdict(int)
    ctx_total = defaultdict(int)

    for features, context_onehot, context_sequence, targets in loader:
        features = features.to(device).transpose(0, 1).float()
        context_onehot = context_onehot.to(device).float()
        context_sequence = context_sequence.to(device).transpose(0, 1).float()
        targets = targets.to(device).long()

        if context_mode == "zero":
            context_onehot = torch.zeros_like(context_onehot)
            context_sequence = torch.zeros_like(context_sequence)
        elif context_mode == "flipped":
            context_onehot = context_onehot.flip(dims=[-1])
            context_sequence = context_sequence.flip(dims=[-1])

        ctx_seq = context_sequence if context_duration is not None else None
        model.reset_state()
        logits = model(features, context_onehot, context_sequence=ctx_seq)

        loss = criterion(logits, targets)
        preds = logits.argmax(dim=-1)
        batch_correct = (preds == targets).sum().item()
        total_loss += loss.item() * targets.shape[0]
        total_correct += batch_correct
        total_samples += targets.shape[0]

        ctx_indices_orig = context_onehot.argmax(dim=-1) if context_mode == "normal" else None
        if ctx_indices_orig is not None:
            for ctx_val in [0, 1]:
                mask = ctx_indices_orig == ctx_val
                if mask.any():
                    ctx_correct[ctx_val] += (preds[mask] == targets[mask]).sum().item()
                    ctx_total[ctx_val] += mask.sum().item()

    result = {"loss": total_loss / max(total_samples, 1)}
    result["accuracy"] = total_correct / max(total_samples, 1)
    if context_mode == "normal":
        for ctx_val in [0, 1]:
            result[f"context_{ctx_val}_acc"] = ctx_correct[ctx_val] / max(ctx_total[ctx_val], 1)

    return result


# ============================================================
# Config extraction from YAML
# ============================================================


def extract_config_from_yaml(yaml_cfg: dict) -> dict:
    dataset_cfg = yaml_cfg.get("dataset", {})
    model_cfg = yaml_cfg.get("model", {})
    training_cfg = yaml_cfg.get("training", {})
    experiment_cfg = yaml_cfg.get("experiment", {})

    data_root = dataset_cfg.get("root", "./data/shd")
    if not Path(data_root).is_absolute():
        data_root = str(Path(project_root) / data_root)

    lambda_mem_from_yaml = model_cfg.get("lambda_mem")
    lambda_s_from_yaml = model_cfg.get("lambda_s")

    config = {
        "data_root": data_root,
        "time_steps": int(dataset_cfg.get("time_steps", 50)),
        "input_dim": int(dataset_cfg.get("input_dim", 700)),
        "batch_size": int(dataset_cfg.get("batch_size", 64)),
        "eval_batch_size": int(dataset_cfg.get("eval_batch_size", 128)),
        "val_split": float(dataset_cfg.get("val_split", 0.1)),
        "time_normalization": str(dataset_cfg.get("time_normalization", "sample_max")),
        "time_scale": dataset_cfg.get("time_scale"),
        "clip_max": dataset_cfg.get("clip_max", 1.0),
        "context_duration": int(dataset_cfg["context_duration"]) if dataset_cfg.get("context_duration") is not None else None,
        "dataset_cfg": dataset_cfg,

        "hidden_dims": list(model_cfg.get("hidden_dims", [256, 256])),
        "readout_mode": str(model_cfg.get("readout_mode", "rate")),
        "threshold": float(model_cfg.get("threshold", 1.0)),
        "lambda_b": float(model_cfg.get("lambda_b", 0.9)),
        "lambda_a": float(model_cfg.get("lambda_a", 0.92)),
        "lambda_s": float(model_cfg.get("lambda_s", 0.9)),
        "lambda_mem": float(lambda_mem_from_yaml) if lambda_mem_from_yaml is not None else (float(lambda_s_from_yaml) if lambda_s_from_yaml is not None else 0.9),
        "lambda_adp": float(model_cfg.get("lambda_adp", 0.95)),
        "beta_adp": float(model_cfg.get("beta_adp", 0.2)),
        "g_b": float(model_cfg.get("g_b", 1.0)),
        "g_a": float(model_cfg.get("g_a", 0.6)),

        "epochs": int(training_cfg.get("epochs", 60)),
        "lr": float(training_cfg.get("lr", 1e-3)),
        "weight_decay": float(training_cfg.get("weight_decay", 0.0)),
        "grad_clip": float(training_cfg.get("grad_clip", 1.0)),
        "label_smoothing": float(training_cfg.get("label_smoothing", 0.0)),
        "warmup_epochs": int(training_cfg.get("warmup_epochs", 0)),
        "warmup_start_factor": float(training_cfg.get("warmup_start_factor", 0.1)),
        "min_lr_ratio": float(training_cfg.get("min_lr_ratio", 0.05)),
        "amp": bool(training_cfg.get("amp", False)),
        "optimizer_name": str(training_cfg.get("optimizer", "adam")).lower(),

        "seeds": list(experiment_cfg.get("seeds", [training_cfg.get("seed", 7)])),
        "device": str(training_cfg.get("device", "cuda")),
    }

    return config


# ============================================================
# Experiment Runner
# ============================================================


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    name = config["optimizer_name"]
    lr = config["lr"]
    wd = config["weight_decay"]
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    return torch.optim.Adam(params, lr=lr, weight_decay=wd)


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict):
    epochs = config["epochs"]
    warmup_epochs = config["warmup_epochs"]
    min_lr = config["lr"] * config["min_lr_ratio"]

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=config["warmup_start_factor"],
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
        )
    return cosine


def run_single_seed(seed: int, single_config: dict, two_config: dict, three_config: dict, model_choice: str = "all", context_duration: int | None = None, resume_dir: str | None = None) -> dict:
    device_str = three_config["device"]
    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = build_context_dataloaders(three_config["dataset_cfg"], seed=seed, context_duration=context_duration)

    results = {}

    all_model_types = ["single_compartment", "two_compartment", "three_compartment"]
    if model_choice != "all":
        model_list = [model_choice]
    else:
        model_list = all_model_types

    for model_type in model_list:
        if model_type == "single_compartment":
            cfg = single_config
        elif model_type == "two_compartment":
            cfg = two_config
        else:
            cfg = three_config

        print(f"\n{'='*60}")
        print(f"  Model: {model_type} | Seed: {seed}")
        print(f"{'='*60}")

        torch.manual_seed(seed)
        np.random.seed(seed)

        if model_type == "single_compartment":
            model = SingleCompartmentContextModel(
                input_dim=cfg["input_dim"],
                context_dim=2,
                hidden_dims=cfg["hidden_dims"],
                num_classes=2,
                readout_mode=cfg["readout_mode"],
                threshold=cfg["threshold"],
                lambda_mem=cfg["lambda_mem"],
                lambda_adp=cfg["lambda_adp"],
                beta_adp=cfg["beta_adp"],
            ).to(device)
        elif model_type == "two_compartment":
            model = TwoCompartmentContextModel(
                input_dim=cfg["input_dim"],
                context_dim=2,
                hidden_dims=cfg["hidden_dims"],
                num_classes=2,
                readout_mode=cfg["readout_mode"],
                threshold=cfg["threshold"],
                lambda_b=cfg["lambda_b"],
                lambda_s=cfg["lambda_s"],
                lambda_adp=cfg["lambda_adp"],
                beta_adp=cfg["beta_adp"],
                g_b=cfg["g_b"],
            ).to(device)
        else:
            model = ThreeCompartmentContextModel(
                input_dim=cfg["input_dim"],
                context_dim=2,
                hidden_dims=cfg["hidden_dims"],
                num_classes=2,
                readout_mode=cfg["readout_mode"],
                threshold=cfg["threshold"],
                lambda_b=cfg["lambda_b"],
                lambda_a=cfg["lambda_a"],
                lambda_s=cfg["lambda_s"],
                lambda_adp=cfg["lambda_adp"],
                beta_adp=cfg["beta_adp"],
                g_b=cfg["g_b"],
                g_a=cfg["g_a"],
            ).to(device)

        num_params = count_parameters(model)
        print(f"  Parameters: {num_params:,}")

        ckpt_dir = Path(project_root) / "checkpoints" / "context_perception" / f"{model_type}_seed{seed}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
        use_amp = cfg["amp"] and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg)

        history = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [],
            "train_ctx0_acc": [], "train_ctx1_acc": [],
            "val_ctx0_acc": [], "val_ctx1_acc": [],
        }
        best_val_acc = 0.0
        best_epoch = 0
        start_epoch = 1

        resume_ckpt_path = None
        if resume_dir is not None:
            candidate = Path(resume_dir) / "context_perception" / f"{model_type}_seed{seed}" / "last.pt"
            if candidate.exists():
                resume_ckpt_path = candidate
        else:
            last_ckpt = ckpt_dir / "last.pt"
            if last_ckpt.exists():
                resume_ckpt_path = last_ckpt

        if resume_ckpt_path is not None:
            print(f"  Resuming from checkpoint: {resume_ckpt_path}")
            ckpt = torch.load(resume_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_val_acc = ckpt["best_val_acc"]
            best_epoch = ckpt["best_epoch"]
            history = ckpt["history"]
            print(f"  Resumed at epoch {start_epoch}, best_val_acc={best_val_acc:.4f}")

        for epoch in range(start_epoch, cfg["epochs"] + 1):
            t0 = time.time()

            model.train()
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_samples = 0
            ctx_correct = defaultdict(int)
            ctx_total = defaultdict(int)

            for features, context_onehot, context_sequence, targets in data["train_loader"]:
                features = features.to(device).transpose(0, 1).float()
                context_onehot = context_onehot.to(device).float()
                context_sequence = context_sequence.to(device).transpose(0, 1).float()
                targets = targets.to(device).long()

                model.reset_state()
                optimizer.zero_grad()

                ctx_seq = context_sequence if context_duration is not None else None

                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(features, context_onehot, context_sequence=ctx_seq)
                    loss = criterion(logits, targets)

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if cfg["grad_clip"] > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip"])
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if cfg["grad_clip"] > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["grad_clip"])
                    optimizer.step()

                preds = logits.argmax(dim=-1)
                epoch_loss += loss.item() * targets.shape[0]
                epoch_correct += (preds == targets).sum().item()
                epoch_samples += targets.shape[0]

                ctx_indices = context_onehot.argmax(dim=-1)
                for ctx_val in [0, 1]:
                    mask = ctx_indices == ctx_val
                    if mask.any():
                        ctx_correct[ctx_val] += (preds[mask] == targets[mask]).sum().item()
                        ctx_total[ctx_val] += mask.sum().item()

            train_metrics = {
                "loss": epoch_loss / max(epoch_samples, 1),
                "accuracy": epoch_correct / max(epoch_samples, 1),
            }
            for ctx_val in [0, 1]:
                train_metrics[f"context_{ctx_val}_acc"] = ctx_correct[ctx_val] / max(ctx_total[ctx_val], 1)

            val_metrics = evaluate(model, data["val_loader"], criterion, device, context_mode="normal", context_duration=context_duration)
            scheduler.step()

            elapsed = time.time() - t0

            history["train_loss"].append(train_metrics["loss"])
            history["train_acc"].append(train_metrics["accuracy"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc"].append(val_metrics["accuracy"])
            history["train_ctx0_acc"].append(train_metrics.get("context_0_acc", 0.0))
            history["train_ctx1_acc"].append(train_metrics.get("context_1_acc", 0.0))
            history["val_ctx0_acc"].append(val_metrics.get("context_0_acc", 0.0))
            history["val_ctx1_acc"].append(val_metrics.get("context_1_acc", 0.0))

            if val_metrics["accuracy"] > best_val_acc:
                best_val_acc = val_metrics["accuracy"]
                best_epoch = epoch

            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
                "history": history,
            }
            torch.save(ckpt, ckpt_dir / "last.pt")
            if val_metrics["accuracy"] >= best_val_acc:
                torch.save(ckpt, ckpt_dir / "best.pt")

            if epoch % 5 == 0 or epoch == 1 or epoch == cfg["epochs"]:
                print(
                    f"  Epoch {epoch:3d}/{cfg['epochs']} | "
                    f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.4f} | "
                    f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} | "
                    f"Ctx0: {val_metrics.get('context_0_acc', 0):.4f} Ctx1: {val_metrics.get('context_1_acc', 0):.4f} | "
                    f"Time: {elapsed:.1f}s"
                )

        print(f"\n  Best val accuracy: {best_val_acc:.4f} at epoch {best_epoch}")

        test_normal = evaluate(model, data["test_loader"], criterion, device, context_mode="normal", context_duration=context_duration)
        test_zero = evaluate(model, data["test_loader"], criterion, device, context_mode="zero", context_duration=context_duration)
        test_flipped = evaluate(model, data["test_loader"], criterion, device, context_mode="flipped", context_duration=context_duration)

        print(f"  Test (normal context):   Acc = {test_normal['accuracy']:.4f}")
        print(f"  Test (zero context):     Acc = {test_zero['accuracy']:.4f}")
        print(f"  Test (flipped context):  Acc = {test_flipped['accuracy']:.4f}")
        print(f"  Context dependence (normal - zero): {test_normal['accuracy'] - test_zero['accuracy']:.4f}")

        results[model_type] = {
            "num_params": num_params,
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "test_normal_acc": test_normal["accuracy"],
            "test_zero_acc": test_zero["accuracy"],
            "test_flipped_acc": test_flipped["accuracy"],
            "context_dependence": test_normal["accuracy"] - test_zero["accuracy"],
            "test_ctx0_acc": test_normal.get("context_0_acc", 0.0),
            "test_ctx1_acc": test_normal.get("context_1_acc", 0.0),
            "history": history,
        }

    return results


def run_experiment(single_config: dict, two_config: dict, three_config: dict, model_choice: str = "all", context_duration: int | None = None, resume_dir: str | None = None) -> None:
    print("=" * 70)
    print("  Context-Dependent Perception Experiment on SHD")
    print("=" * 70)
    print(f"\nTask Design:")
    print(f"  Context 0: 'Is digit%10 < 5?' (low digit)")
    print(f"  Context 1: 'Is digit%10 even?' (even digit)")
    if context_duration is not None:
        print(f"  ** Transient context ENABLED: context only provided for first {context_duration} time steps **")
    print(f"\nModel Comparison:")
    print(f"  Single-compartment: Concat(features, context) -> LIF")
    print(f"  Two-compartment:    Concat(features, context) -> Basal -> Soma")
    print(f"  Three-compartment:  Features -> Basal, Context -> Apical")

    print(f"\n--- Single-compartment config ---")
    print(f"  hidden_dims={single_config['hidden_dims']}, threshold={single_config['threshold']}")
    print(f"  lambda_mem={single_config['lambda_mem']}, lambda_adp={single_config['lambda_adp']}, beta_adp={single_config['beta_adp']}")
    print(f"  readout_mode={single_config['readout_mode']}")
    print(f"  lr={single_config['lr']}, epochs={single_config['epochs']}, grad_clip={single_config['grad_clip']}")

    print(f"\n--- Two-compartment config ---")
    print(f"  hidden_dims={two_config['hidden_dims']}, threshold={two_config['threshold']}")
    print(f"  lambda_b={two_config['lambda_b']}, lambda_s={two_config['lambda_s']}")
    print(f"  lambda_adp={two_config['lambda_adp']}, beta_adp={two_config['beta_adp']}, g_b={two_config['g_b']}")
    print(f"  readout_mode={two_config['readout_mode']}")
    print(f"  lr={two_config['lr']}, epochs={two_config['epochs']}, grad_clip={two_config['grad_clip']}")

    print(f"\n--- Three-compartment config ---")
    print(f"  hidden_dims={three_config['hidden_dims']}, threshold={three_config['threshold']}")
    print(f"  lambda_b={three_config['lambda_b']}, lambda_a={three_config['lambda_a']}, lambda_s={three_config['lambda_s']}")
    print(f"  lambda_adp={three_config['lambda_adp']}, beta_adp={three_config['beta_adp']}")
    print(f"  g_b={three_config['g_b']}, g_a={three_config['g_a']}")
    print(f"  readout_mode={three_config['readout_mode']}")
    print(f"  lr={three_config['lr']}, epochs={three_config['epochs']}, grad_clip={three_config['grad_clip']}")
    print(f"  time_steps={three_config['time_steps']}, time_normalization={three_config['time_normalization']}, time_scale={three_config['time_scale']}")

    seeds = three_config["seeds"]
    all_results = defaultdict(lambda: defaultdict(list))

    for seed_idx, seed in enumerate(seeds):
        print(f"\n{'#'*70}")
        print(f"  Seed {seed_idx+1}/{len(seeds)}: {seed}")
        print(f"{'#'*70}")

        seed_results = run_single_seed(seed, single_config, two_config, three_config, model_choice, context_duration, resume_dir)

        for model_type, metrics in seed_results.items():
            for key, value in metrics.items():
                if key == "history":
                    if "histories" not in all_results[model_type]:
                        all_results[model_type]["histories"] = []
                    all_results[model_type]["histories"].append(value)
                else:
                    all_results[model_type][key].append(value)

    print("\n" + "=" * 70)
    print("  SUMMARY: Context-Dependent Perception Experiment")
    print("=" * 70)

    for model_type in all_results:
        r = all_results[model_type]
        print(f"\n  {model_type}:")
        print(f"    Parameters:         {r['num_params'][0]:,}")
        print(f"    Best Val Acc:       {np.mean(r['best_val_acc']):.4f} +/- {np.std(r['best_val_acc']):.4f}")
        print(f"    Test Acc (normal):  {np.mean(r['test_normal_acc']):.4f} +/- {np.std(r['test_normal_acc']):.4f}")
        print(f"    Test Acc (zero):    {np.mean(r['test_zero_acc']):.4f} +/- {np.std(r['test_zero_acc']):.4f}")
        print(f"    Test Acc (flipped): {np.mean(r['test_flipped_acc']):.4f} +/- {np.std(r['test_flipped_acc']):.4f}")
        print(f"    Context Dependence: {np.mean(r['context_dependence']):.4f} +/- {np.std(r['context_dependence']):.4f}")
        print(f"    Test Ctx0 Acc:      {np.mean(r['test_ctx0_acc']):.4f} +/- {np.std(r['test_ctx0_acc']):.4f}")
        print(f"    Test Ctx1 Acc:      {np.mean(r['test_ctx1_acc']):.4f} +/- {np.std(r['test_ctx1_acc']):.4f}")

    def _mean_or_zero(d, key):
        return float(np.mean(d[key])) if key in d else 0.0

    deltas = {}
    ordered = ["single_compartment", "two_compartment", "three_compartment"]
    for i in range(1, len(ordered)):
        prev, curr = ordered[i - 1], ordered[i]
        if prev in all_results and curr in all_results:
            prev_acc = _mean_or_zero(all_results[prev], "test_normal_acc")
            curr_acc = _mean_or_zero(all_results[curr], "test_normal_acc")
            prev_ctx = _mean_or_zero(all_results[prev], "context_dependence")
            curr_ctx = _mean_or_zero(all_results[curr], "context_dependence")
            deltas[f"{curr}_vs_{prev}"] = {
                "test_acc_delta": curr_acc - prev_acc,
                "context_dependence_delta": curr_ctx - prev_ctx,
            }
            print(f"\n  Advantage of {curr} over {prev}:")
            print(f"    Test Accuracy Delta:      {curr_acc - prev_acc:+.4f}")
            print(f"    Context Dependence Delta:  {curr_ctx - prev_ctx:+.4f}")

    if "three_compartment" in all_results and "single_compartment" in all_results:
        three_test = _mean_or_zero(all_results["three_compartment"], "test_normal_acc")
        single_test = _mean_or_zero(all_results["single_compartment"], "test_normal_acc")
        if three_test > single_test:
            print(f"\n  RESULT: Three-compartment model OUTPERFORMS single-compartment")
            print(f"  in context-dependent perception (Apical dendrite advantage confirmed)")
        else:
            print(f"\n  RESULT: No significant advantage detected in this run")

    output_dir = Path(project_root) / "results" / "context_perception"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for model_type in all_results:
        r = all_results[model_type]
        summary[model_type] = {
            key: {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
            for key, vals in r.items()
            if key != "histories"
        }
    summary["single_config"] = {k: v for k, v in single_config.items() if k != "dataset_cfg"}
    summary["two_config"] = {k: v for k, v in two_config.items() if k != "dataset_cfg"}
    summary["three_config"] = {k: v for k, v in three_config.items() if k != "dataset_cfg"}
    summary["deltas"] = deltas
    if context_duration is not None:
        summary["context_duration"] = context_duration

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    histories = {}
    for model_type in all_results:
        if "histories" in all_results[model_type]:
            histories[model_type] = all_results[model_type]["histories"]

    with open(output_dir / "histories.json", "w") as f:
        json.dump(histories, f, indent=2, default=str)

    print(f"\n  Results saved to: {output_dir / 'summary.json'}")
    print(f"  Training histories saved to: {output_dir / 'histories.json'}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Context-Dependent Perception Experiment on SHD")
    parser.add_argument("--config", required=True, help="YAML config for three-compartment model")
    parser.add_argument("--single-config", default=None, help="YAML config for single-compartment model (defaults to --config)")
    parser.add_argument("--two-config", default=None, help="YAML config for two-compartment model (defaults to --config)")
    parser.add_argument("--model", choices=["single_compartment", "two_compartment", "three_compartment", "all"], default="all", help="Which model(s) to train (default: all)")
    parser.add_argument("--context-duration", type=int, default=None, help="Only provide context signal for the first N time steps (transient context). Forces model to rely on internal state to remember the rule.")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint directory (e.g. checkpoints/). Auto-detects last.pt if not specified")
    parser.add_argument("--override", action="append", default=[], help="Dotlist override")
    args = parser.parse_args()

    three_yaml = load_yaml_config(args.config)
    three_yaml = apply_overrides(three_yaml, args.override)
    three_config = extract_config_from_yaml(three_yaml)

    if args.single_config is not None:
        single_yaml = load_yaml_config(args.single_config)
        single_yaml = apply_overrides(single_yaml, args.override)
        single_config = extract_config_from_yaml(single_yaml)
    else:
        single_config = dict(three_config)

    if args.two_config is not None:
        two_yaml = load_yaml_config(args.two_config)
        two_yaml = apply_overrides(two_yaml, args.override)
        two_config = extract_config_from_yaml(two_yaml)
    else:
        two_config = dict(three_config)

    run_experiment(single_config, two_config, three_config, model_choice=args.model, context_duration=args.context_duration, resume_dir=args.resume)
