from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch


def plot_dynamics_artifact(payload_path: str | Path, output_path: str | Path) -> None:
    payload_path = Path(payload_path)
    output_path = Path(output_path)
    if not payload_path.exists():
        return
    payload = torch.load(payload_path, map_location="cpu")
    layers = payload.get("layers", [])
    if not layers:
        return

    first = layers[0]
    modulatory = payload.get("modulatory")
    plot_keys = ["basal", "apical", "soma", "spike"]
    if modulatory:
        plot_keys.append("modulatory")

    fig, axes = plt.subplots(len(plot_keys), 1, figsize=(10, 2.5 * len(plot_keys)), sharex=True)
    if len(plot_keys) == 1:
        axes = [axes]

    for axis, key in zip(axes, plot_keys):
        if key == "modulatory":
            trace = modulatory[0][:, 0, 0].numpy()
            axis.plot(trace)
            axis.set_title("Layer 0 modulatory")
            continue
        if key not in first:
            continue
        trace = first[key][:, 0, 0].numpy()
        axis.plot(trace)
        axis.set_title(f"Layer 0 {key}")
    axes[-1].set_xlabel("Time step")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
