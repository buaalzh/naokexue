#!/usr/bin/env python3
"""
Three-Compartment Model Membrane Potential Dynamics Visualization
=================================================================

Records and visualizes soma/apical/basal compartment potentials over time
under transient context conditions, providing direct evidence for the
"isolated storage" claim: the apical compartment maintains context
information after the external context signal disappears.

Usage:
    conda run -n SNN python experiments/visualize_dynamics.py
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch

from experiments.context_perception import (
    ContextDependentSHDDataset,
    ThreeCompartmentContextModel,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CKPT_PATH = project_root / "checkpoints" / "context_perception - 副本" / "three_compartment_seed0" / "best.pt"
OUTPUT_DIR = project_root / "results" / "dynamics_visualization"
CONTEXT_DURATION = 10
NUM_SAMPLES = 200
TIME_STEPS = 64
INPUT_DIM = 700
SEED = 42

MODEL_PARAMS = {
    "input_dim": 700,
    "context_dim": 2,
    "hidden_dims": [160, 160, 80],
    "num_classes": 2,
    "readout_mode": "voltage",
    "threshold": 1.1,
    "lambda_b": 0.96,
    "lambda_a": 0.99,
    "lambda_s": 0.9,
    "lambda_adp": 0.98,
    "beta_adp": 0.18,
    "g_b": 1.0,
    "g_a": 2.0,
}

DATASET_PARAMS = {
    "time_steps": TIME_STEPS,
    "input_dim": INPUT_DIM,
    "time_normalization": "fixed_duration",
    "time_scale": 1.2,
    "clip_max": 1.0,
}


@torch.no_grad()
def record_dynamics(
    model: ThreeCompartmentContextModel,
    features: torch.Tensor,
    context_onehot: torch.Tensor,
    context_sequence: torch.Tensor,
) -> dict[str, dict[str, torch.Tensor]]:
    T, B, _ = features.shape

    apical_signals = []
    for proj in model.context_projections:
        flat = context_sequence.reshape(-1, context_sequence.shape[-1])
        apical_flat = proj(flat)
        apical = apical_flat.reshape(T, -1, proj.out_features)
        apical_signals.append(apical)

    model.reset_state()

    all_layer_dynamics = []
    sequence = features
    for i, layer in enumerate(model.layers):
        spikes, cache = layer(
            sequence, modulatory=apical_signals[i], batch_first=False, record=True
        )
        all_layer_dynamics.append(cache)
        sequence = spikes

    result = {}
    for layer_idx, cache in enumerate(all_layer_dynamics):
        result[f"layer_{layer_idx}"] = {k: v.cpu() for k, v in cache.items()}

    return result


def load_test_data(context_duration: int, num_samples: int, seed: int = 42):
    data_root = project_root / "data" / "shd"
    test_path = data_root / "shd_test.h5"

    dataset = ContextDependentSHDDataset(
        h5_path=test_path,
        context_duration=context_duration,
        seed=seed + 10000,
        **DATASET_PARAMS,
    )

    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:num_samples]
    subset = torch.utils.data.Subset(dataset, indices)

    features_list = []
    context_onehot_list = []
    context_sequence_list = []
    targets_list = []

    for idx in range(len(subset)):
        f, co, cs, t = subset[idx]
        features_list.append(f)
        context_onehot_list.append(co)
        context_sequence_list.append(cs)
        targets_list.append(t)

    features = torch.stack(features_list).transpose(0, 1)
    context_onehot = torch.stack(context_onehot_list)
    context_sequence = torch.stack(context_sequence_list).transpose(0, 1)
    targets = torch.stack(targets_list)

    return features, context_onehot, context_sequence, targets


def plot_dynamics(
    dynamics: dict,
    context_labels: torch.Tensor,
    context_duration: int,
    time_steps: int,
    output_dir: Path,
):
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "font.family": "serif",
    })

    ctx_labels = context_labels.numpy()
    mask_ctx0 = ctx_labels == 0
    mask_ctx1 = ctx_labels == 1
    time_axis = np.arange(time_steps)

    top_dynamics = dynamics["layer_2"]

    # ============================================================
    # Figure 1: Main dynamics (paper quality)
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(
        "Three-Compartment Model: Membrane Potential Dynamics Under Transient Context",
        fontsize=14, fontweight="bold", y=0.98,
    )

    # (a) Top layer apical potential
    ax = axes[0, 0]
    apical = top_dynamics["apical"].numpy()
    apical_mean_ctx0 = apical[:, mask_ctx0, :].mean(axis=(1, 2))
    apical_mean_ctx1 = apical[:, mask_ctx1, :].mean(axis=(1, 2))
    apical_std_ctx0 = apical[:, mask_ctx0, :].mean(axis=2).std(axis=1)
    apical_std_ctx1 = apical[:, mask_ctx1, :].mean(axis=2).std(axis=1)

    ax.plot(time_axis, apical_mean_ctx0, color="#2166ac", label="Context 0 (low digit?)", linewidth=1.5)
    ax.plot(time_axis, apical_mean_ctx1, color="#b2182b", label="Context 1 (even digit?)", linewidth=1.5)
    ax.fill_between(time_axis, apical_mean_ctx0 - apical_std_ctx0, apical_mean_ctx0 + apical_std_ctx0,
                    color="#2166ac", alpha=0.15)
    ax.fill_between(time_axis, apical_mean_ctx1 - apical_std_ctx1, apical_mean_ctx1 + apical_std_ctx1,
                    color="#b2182b", alpha=0.15)
    ax.axvline(x=context_duration, color="gray", linestyle="--", linewidth=1.2, label="Context signal ends")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Mean apical potential")
    ax.set_title("(a) Top layer apical compartment")
    ax.legend(loc="upper right")
    ax.set_xlim(0, time_steps - 1)

    # (b) Top layer soma potential
    ax = axes[0, 1]
    soma = top_dynamics["soma"].numpy()
    soma_mean_ctx0 = soma[:, mask_ctx0, :].mean(axis=(1, 2))
    soma_mean_ctx1 = soma[:, mask_ctx1, :].mean(axis=(1, 2))
    soma_std_ctx0 = soma[:, mask_ctx0, :].mean(axis=2).std(axis=1)
    soma_std_ctx1 = soma[:, mask_ctx1, :].mean(axis=2).std(axis=1)

    ax.plot(time_axis, soma_mean_ctx0, color="#2166ac", label="Context 0", linewidth=1.5)
    ax.plot(time_axis, soma_mean_ctx1, color="#b2182b", label="Context 1", linewidth=1.5)
    ax.fill_between(time_axis, soma_mean_ctx0 - soma_std_ctx0, soma_mean_ctx0 + soma_std_ctx0,
                    color="#2166ac", alpha=0.15)
    ax.fill_between(time_axis, soma_mean_ctx1 - soma_std_ctx1, soma_mean_ctx1 + soma_std_ctx1,
                    color="#b2182b", alpha=0.15)
    ax.axvline(x=context_duration, color="gray", linestyle="--", linewidth=1.2, label="Context signal ends")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Mean soma potential")
    ax.set_title("(b) Top layer soma compartment")
    ax.legend(loc="upper right")
    ax.set_xlim(0, time_steps - 1)

    # (c) Top layer spike rate over time
    ax = axes[1, 0]
    spikes = top_dynamics["spike"].numpy()
    spike_rate_ctx0 = spikes[:, mask_ctx0, :].mean(axis=(1, 2))
    spike_rate_ctx1 = spikes[:, mask_ctx1, :].mean(axis=(1, 2))
    spike_rate_std_ctx0 = spikes[:, mask_ctx0, :].mean(axis=2).std(axis=1)
    spike_rate_std_ctx1 = spikes[:, mask_ctx1, :].mean(axis=2).std(axis=1)

    ax.plot(time_axis, spike_rate_ctx0, color="#2166ac", label="Context 0", linewidth=1.5)
    ax.plot(time_axis, spike_rate_ctx1, color="#b2182b", label="Context 1", linewidth=1.5)
    ax.fill_between(time_axis, spike_rate_ctx0 - spike_rate_std_ctx0, spike_rate_ctx0 + spike_rate_std_ctx0,
                    color="#2166ac", alpha=0.15)
    ax.fill_between(time_axis, spike_rate_ctx1 - spike_rate_std_ctx1, spike_rate_ctx1 + spike_rate_std_ctx1,
                    color="#b2182b", alpha=0.15)
    ax.axvline(x=context_duration, color="gray", linestyle="--", linewidth=1.2, label="Context signal ends")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Mean spike rate")
    ax.set_title("(c) Top layer spike activity")
    ax.legend(loc="upper right")
    ax.set_xlim(0, time_steps - 1)

    # (d) Apical context separability (d')
    ax = axes[1, 1]
    apical_per_sample_ctx0 = apical[:, mask_ctx0, :].mean(axis=2)
    apical_per_sample_ctx1 = apical[:, mask_ctx1, :].mean(axis=2)

    separation = np.abs(
        apical_per_sample_ctx0.mean(axis=1) - apical_per_sample_ctx1.mean(axis=1)
    )
    pooled_std = np.sqrt(
        (apical_per_sample_ctx0.var(axis=1) + apical_per_sample_ctx1.var(axis=1)) / 2 + 1e-8
    )
    d_prime = separation / pooled_std

    ax.plot(time_axis, d_prime, color="#4daf4a", linewidth=2)
    ax.axvline(x=context_duration, color="gray", linestyle="--", linewidth=1.2, label="Context signal ends")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Context separability (d')")
    ax.set_title("(d) Apical context separability over time")
    ax.legend(loc="upper right")
    ax.set_xlim(0, time_steps - 1)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_dir / "three_comp_dynamics_main.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_dir / 'three_comp_dynamics_main.png'}")

    # ============================================================
    # Figure 2: All layers dynamics
    # ============================================================
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    fig.suptitle(
        "Three-Compartment Model: Layer-wise Dynamics Under Transient Context",
        fontsize=14, fontweight="bold", y=0.99,
    )

    for layer_idx in range(3):
        layer_key = f"layer_{layer_idx}"
        layer_dyn = dynamics[layer_key]
        hidden_dim = layer_dyn["apical"].shape[2]

        for col, (compartment, title_prefix) in enumerate([
            ("apical", "Apical"), ("soma", "Soma"), ("spike", "Spike rate")
        ]):
            ax = axes[layer_idx, col]
            data = layer_dyn[compartment].numpy()

            mean_ctx0 = data[:, mask_ctx0, :].mean(axis=(1, 2))
            mean_ctx1 = data[:, mask_ctx1, :].mean(axis=(1, 2))
            std_ctx0 = data[:, mask_ctx0, :].mean(axis=2).std(axis=1)
            std_ctx1 = data[:, mask_ctx1, :].mean(axis=2).std(axis=1)

            ax.plot(time_axis, mean_ctx0, color="#2166ac", label="Ctx 0", linewidth=1.3)
            ax.plot(time_axis, mean_ctx1, color="#b2182b", label="Ctx 1", linewidth=1.3)
            ax.fill_between(time_axis, mean_ctx0 - std_ctx0, mean_ctx0 + std_ctx0,
                            color="#2166ac", alpha=0.12)
            ax.fill_between(time_axis, mean_ctx1 - std_ctx1, mean_ctx1 + std_ctx1,
                            color="#b2182b", alpha=0.12)
            ax.axvline(x=context_duration, color="gray", linestyle="--", linewidth=1)
            ax.set_xlabel("Time step")
            ax.set_ylabel(title_prefix if layer_idx == 0 else "")
            ax.set_title(f"Layer {layer_idx} ({hidden_dim}d) - {title_prefix}")
            if layer_idx == 0 and col == 2:
                ax.legend(loc="upper right")
            ax.set_xlim(0, time_steps - 1)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_dir / "three_comp_dynamics_all_layers.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_dir / 'three_comp_dynamics_all_layers.png'}")

    # ============================================================
    # Figure 3: Individual neuron traces (top layer)
    # ============================================================
    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    fig.suptitle(
        "Top Layer Individual Neuron Dynamics (Transient Context)",
        fontsize=14, fontweight="bold", y=0.99,
    )

    apical_data = top_dynamics["apical"].numpy()
    soma_data = top_dynamics["soma"].numpy()

    apical_diff = np.abs(
        apical_data[:, mask_ctx0, :].mean(axis=1) - apical_data[:, mask_ctx1, :].mean(axis=1)
    )
    most_separated_neurons = np.argsort(apical_diff.mean(axis=0))[::-1][:4]

    for col, neuron_idx in enumerate(most_separated_neurons):
        ax = axes[0, col]
        for t in range(min(5, mask_ctx0.sum())):
            ax.plot(time_axis, apical_data[:, mask_ctx0, :][:, t, neuron_idx],
                    color="#2166ac", alpha=0.3, linewidth=0.5)
        for t in range(min(5, mask_ctx1.sum())):
            ax.plot(time_axis, apical_data[:, mask_ctx1, :][:, t, neuron_idx],
                    color="#b2182b", alpha=0.3, linewidth=0.5)
        ax.plot(time_axis, apical_data[:, mask_ctx0, neuron_idx].mean(axis=1),
                color="#2166ac", linewidth=2, label="Ctx 0")
        ax.plot(time_axis, apical_data[:, mask_ctx1, neuron_idx].mean(axis=1),
                color="#b2182b", linewidth=2, label="Ctx 1")
        ax.axvline(x=context_duration, color="gray", linestyle="--", linewidth=1)
        ax.set_title(f"Neuron {neuron_idx} - Apical")
        ax.set_xlabel("Time step")
        if col == 0:
            ax.set_ylabel("Apical potential")
        ax.legend(fontsize=7)

        ax = axes[1, col]
        ax.plot(time_axis, soma_data[:, mask_ctx0, neuron_idx].mean(axis=1),
                color="#2166ac", linewidth=2, label="Ctx 0")
        ax.plot(time_axis, soma_data[:, mask_ctx1, neuron_idx].mean(axis=1),
                color="#b2182b", linewidth=2, label="Ctx 1")
        ax.axvline(x=context_duration, color="gray", linestyle="--", linewidth=1)
        ax.set_title(f"Neuron {neuron_idx} - Soma")
        ax.set_xlabel("Time step")
        if col == 0:
            ax.set_ylabel("Soma potential")
        ax.legend(fontsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_dir / "three_comp_dynamics_individual_neurons.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_dir / 'three_comp_dynamics_individual_neurons.png'}")

    # ============================================================
    # Figure 4: Apical decay analysis after context removal
    # ============================================================
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "Apical Compartment Decay Analysis After Context Removal",
        fontsize=14, fontweight="bold", y=1.02,
    )

    apical_data = top_dynamics["apical"].numpy()
    post_ctx = apical_data[context_duration:, :, :]
    post_time = np.arange(len(post_ctx))

    ax = axes[0]
    apical_ctx0_post = post_ctx[:, mask_ctx0, :].mean(axis=(1, 2))
    apical_ctx1_post = post_ctx[:, mask_ctx1, :].mean(axis=(1, 2))
    apical_ctx0_init = apical_data[context_duration - 1, mask_ctx0, :].mean()
    apical_ctx1_init = apical_data[context_duration - 1, mask_ctx1, :].mean()

    ax.plot(post_time, apical_ctx0_post, color="#2166ac", linewidth=2, label="Context 0")
    ax.plot(post_time, apical_ctx1_post, color="#b2182b", linewidth=2, label="Context 1")
    ax.axhline(y=apical_ctx0_init, color="#2166ac", linestyle=":", alpha=0.5, label="Ctx 0 at removal")
    ax.axhline(y=apical_ctx1_init, color="#b2182b", linestyle=":", alpha=0.5, label="Ctx 1 at removal")
    ax.set_xlabel("Time steps after context removal")
    ax.set_ylabel("Mean apical potential")
    ax.set_title("Apical potential decay trajectory")
    ax.legend(fontsize=8)

    ax = axes[1]
    separation_post = np.abs(
        post_ctx[:, mask_ctx0, :].mean(axis=(1, 2)) - post_ctx[:, mask_ctx1, :].mean(axis=(1, 2))
    )
    separation_at_removal = separation_post[0]
    ax.plot(post_time, separation_post, color="#4daf4a", linewidth=2)
    ax.axhline(y=separation_at_removal, color="#4daf4a", linestyle=":", alpha=0.5,
               label=f"At removal: {separation_at_removal:.4f}")
    ax.set_xlabel("Time steps after context removal")
    ax.set_ylabel("|Ctx0 - Ctx1| apical separation")
    ax.set_title("Context separation persistence in apical compartment")
    ax.legend()

    plt.tight_layout()
    fig.savefig(output_dir / "apical_decay_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_dir / 'apical_decay_analysis.png'}")

    # ============================================================
    # Save numerical data
    # ============================================================
    numerical_data = {
        "context_duration": context_duration,
        "time_steps": time_steps,
        "num_samples_ctx0": int(mask_ctx0.sum()),
        "num_samples_ctx1": int(mask_ctx1.sum()),
        "top_layer_apical_mean_ctx0": apical_mean_ctx0.tolist(),
        "top_layer_apical_mean_ctx1": apical_mean_ctx1.tolist(),
        "top_layer_soma_mean_ctx0": soma_mean_ctx0.tolist(),
        "top_layer_soma_mean_ctx1": soma_mean_ctx1.tolist(),
        "top_layer_spike_rate_ctx0": spike_rate_ctx0.tolist(),
        "top_layer_spike_rate_ctx1": spike_rate_ctx1.tolist(),
        "apical_separation_d_prime": d_prime.tolist(),
    }

    with open(output_dir / "dynamics_data.json", "w") as f:
        json.dump(numerical_data, f, indent=2)
    print(f"  Saved: {output_dir / 'dynamics_data.json'}")


def main():
    print("=" * 70)
    print("  Three-Compartment Model: Membrane Potential Dynamics")
    print("=" * 70)
    print(f"  Checkpoint: {CKPT_PATH}")
    print(f"  Context duration: {CONTEXT_DURATION} / {TIME_STEPS} time steps")
    print(f"  Samples: {NUM_SAMPLES}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    print("\n  Loading three-compartment model...")
    model = ThreeCompartmentContextModel(**MODEL_PARAMS).to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Loaded from epoch {ckpt['epoch']}, best_val_acc={ckpt['best_val_acc']:.4f}")

    print("\n  Loading test data with transient context...")
    features, context_onehot, context_sequence, targets = load_test_data(
        context_duration=CONTEXT_DURATION, num_samples=NUM_SAMPLES, seed=SEED
    )
    features = features.to(device).float()
    context_onehot = context_onehot.to(device).float()
    context_sequence = context_sequence.to(device).float()
    context_labels = context_onehot.argmax(dim=-1).cpu()

    print(f"  Data shape: features={features.shape}, context_seq={context_sequence.shape}")
    print(f"  Context 0 samples: {(context_labels == 0).sum().item()}")
    print(f"  Context 1 samples: {(context_labels == 1).sum().item()}")

    print("\n  Recording dynamics...")
    dynamics = record_dynamics(model, features, context_onehot, context_sequence)
    for key in dynamics:
        print(f"    {key}: {', '.join(f'{k}={v.shape}' for k, v in dynamics[key].items())}")

    print("\n  Generating visualizations...")
    plot_dynamics(
        dynamics=dynamics,
        context_labels=context_labels,
        context_duration=CONTEXT_DURATION,
        time_steps=TIME_STEPS,
        output_dir=OUTPUT_DIR,
    )

    print("\n  Done! All figures saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
