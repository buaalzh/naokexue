from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_training_curves(metrics_csv: str | Path, output_path: str | Path) -> None:
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams.update({'font.size': 16})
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

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(train_frame["epoch"], train_frame["loss"], label="train")
    axes[0].plot(eval_frame["epoch"], eval_frame["loss"], label=eval_label)
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(train_frame["epoch"], train_frame["accuracy"], label="train")
    axes[1].plot(eval_frame["epoch"], eval_frame["accuracy"], label=eval_label)
    axes[1].set_title("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=900)
    plt.close(fig)


if __name__ == "__main__":
    a = "C:/Postgraduate/TC-SNN_lightweight/multicomp_cifar10_pkg-2/新建文件夹/results/shd_three_surrogate_timestep128_cleanval_ls001_e80_1_seed0_20260426_212253/metrics.csv"
    b = "training_curves.pdf"
    plot_training_curves(a, b)
