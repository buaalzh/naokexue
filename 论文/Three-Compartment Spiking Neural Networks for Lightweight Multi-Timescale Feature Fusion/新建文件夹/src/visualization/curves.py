from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_training_curves(metrics_csv: str | Path, output_path: str | Path) -> None:
    metrics_csv = Path(metrics_csv)
    output_path = Path(output_path)
    if not metrics_csv.exists():
        return
    frame = pd.read_csv(metrics_csv)
    train_frame = frame[frame["split"] == "train"]
    eval_frame = frame[frame["split"] == "val"]
    eval_label = "val"
    if eval_frame.empty:
        eval_frame = frame[frame["split"] == "eval"]
        eval_label = "eval"
    if train_frame.empty or eval_frame.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(train_frame["epoch"], train_frame["loss"], label="train")
    axes[0].plot(eval_frame["epoch"], eval_frame["loss"], label=eval_label)
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(train_frame["epoch"], train_frame["accuracy"], label="train")
    axes[1].plot(eval_frame["epoch"], eval_frame["accuracy"], label=eval_label)
    axes[1].set_title("Accuracy")
    axes[1].legend()

    axes[2].plot(train_frame["epoch"], train_frame["spike_rate"], label="spike rate")
    axes[2].plot(train_frame["epoch"], train_frame["modulation_mean"], label="mod mean")
    axes[2].set_title("Activity / Modulation")
    axes[2].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
