from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd


def _load_summary(run_dir: Path) -> dict:
    summary_path = run_dir / "summary.json"
    config_path = run_dir / "config_snapshot.json"
    metrics_path = run_dir / "metrics.csv"
    if not (summary_path.exists() and config_path.exists()):
        return {}
    with summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    best_accuracy = summary.get("best_val_accuracy", summary.get("best_accuracy"))
    best_epoch = summary.get("best_val_epoch")
    best_spike_rate = summary.get("best_val_spike_rate")
    best_energy_proxy = summary.get("best_val_energy_proxy")
    test_accuracy = summary.get("test_accuracy_at_best_val")
    test_spike_rate = summary.get("test_spike_rate_at_best_val")
    test_energy_proxy = summary.get("test_energy_proxy_at_best_val")
    final_accuracy = summary.get("final_test_accuracy")
    final_spike_rate = summary.get("final_test_spike_rate")
    final_energy_proxy = summary.get("final_test_energy_proxy")

    if test_accuracy is None and metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        test_rows = metrics[metrics["split"] == "test_at_best_val"].copy()
        final_rows = metrics[metrics["split"] == "test_final"].copy()
        val_rows = metrics[metrics["split"] == "val"].copy()
        if not test_rows.empty:
            test_row = test_rows.iloc[-1]
            test_accuracy = float(test_row["accuracy"])
            test_spike_rate = float(test_row["spike_rate"])
            test_energy_proxy = float(test_row["energy_proxy"])
        if not final_rows.empty:
            final_row = final_rows.iloc[-1]
            final_accuracy = float(final_row["accuracy"])
            final_spike_rate = float(final_row["spike_rate"])
            final_energy_proxy = float(final_row["energy_proxy"])
        if best_accuracy is None and not val_rows.empty:
            best_row = val_rows.loc[val_rows["accuracy"].idxmax()]
            best_accuracy = float(best_row["accuracy"])
            best_epoch = int(best_row["epoch"])
            best_spike_rate = float(best_row["spike_rate"])
            best_energy_proxy = float(best_row["energy_proxy"])

    if best_accuracy is None and metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        eval_metrics = metrics[metrics["split"] == "eval"].copy()
        if not eval_metrics.empty:
            best_row = eval_metrics.loc[eval_metrics["accuracy"].idxmax()]
            final_row = eval_metrics.iloc[-1]
            best_accuracy = float(best_row["accuracy"])
            best_epoch = int(best_row["epoch"])
            best_spike_rate = float(best_row["spike_rate"])
            best_energy_proxy = float(best_row["energy_proxy"])
            final_accuracy = float(final_row["accuracy"])
            final_spike_rate = float(final_row["spike_rate"])
            final_energy_proxy = float(final_row["energy_proxy"])

    if best_accuracy is None:
        return {}

    return {
        "run_dir": run_dir.name,
        "experiment": summary.get("experiment"),
        "dataset": summary.get("dataset"),
        "compartment_type": summary.get("compartment_type"),
        "training_mode": summary.get("training_mode"),
        "feedback_mode": config.get("training", {}).get("feedback_mode", config.get("model", {}).get("feedback_mode", "fixed")),
        "best_val_accuracy": None if best_accuracy is None else float(best_accuracy),
        "best_val_epoch": None if best_epoch is None else int(best_epoch),
        "best_val_spike_rate": None if best_spike_rate is None else float(best_spike_rate),
        "best_val_energy_proxy": None if best_energy_proxy is None else float(best_energy_proxy),
        "test_accuracy_at_best_val": None if test_accuracy is None else float(test_accuracy),
        "test_spike_rate_at_best_val": None if test_spike_rate is None else float(test_spike_rate),
        "test_energy_proxy_at_best_val": None if test_energy_proxy is None else float(test_energy_proxy),
        "final_test_accuracy": None if final_accuracy is None else float(final_accuracy),
        "final_test_spike_rate": None if final_spike_rate is None else float(final_spike_rate),
        "final_test_energy_proxy": None if final_energy_proxy is None else float(final_energy_proxy),
        "accuracy_per_energy": float(best_accuracy) / max(float(best_energy_proxy or 0.0), 1e-8),
        "accuracy_per_spike": float(best_accuracy) / max(float(best_spike_rate or 0.0), 1e-8),
        "fallback_used": bool(summary.get("fallback_used", False)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate spike / energy statistics from saved runs.")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--experiment-prefix", default=None, help="Optional experiment name prefix filter.")
    parser.add_argument("--output", default=None, help="Optional output csv path.")
    parser.add_argument("--real-only", action="store_true", help="Exclude fallback / synthetic / fake runs.")
    parser.add_argument(
        "--include-fallback",
        action="store_true",
        help="Include synthetic/fallback runs. By default they are excluded.",
    )
    args = parser.parse_args()

    results_root = Path(args.results_root)
    rows = []
    for run_dir in sorted(results_root.iterdir()):
        if not run_dir.is_dir():
            continue
        row = _load_summary(run_dir)
        if not row:
            continue
        if args.experiment_prefix and not str(row["experiment"]).startswith(args.experiment_prefix):
            continue
        if bool(row["fallback_used"]) and (args.real_only or not args.include_fallback):
            continue
        rows.append(row)

    if not rows:
        print("[]")
        return

    output_path = Path(args.output) if args.output else results_root / "energy_summary.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
