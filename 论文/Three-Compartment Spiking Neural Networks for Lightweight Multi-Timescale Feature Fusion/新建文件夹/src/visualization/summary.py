from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_result_bar(summary_csv: str | Path, output_path: str | Path, metric: str = "best_accuracy") -> None:
    summary_csv = Path(summary_csv)
    output_path = Path(output_path)
    if not summary_csv.exists():
        return
    frame = pd.read_csv(summary_csv)
    if frame.empty or metric not in frame.columns:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    positions = list(range(len(frame)))
    ax.bar(positions, frame[metric])
    ax.set_xticks(positions)
    ax.set_xticklabels(frame["experiment"], rotation=30, ha="right")
    ax.set_ylabel(metric)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
