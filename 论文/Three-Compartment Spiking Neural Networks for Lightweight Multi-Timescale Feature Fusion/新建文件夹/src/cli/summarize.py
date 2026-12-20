from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.visualization import plot_result_bar


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize experiment results.")
    parser.add_argument("--results-root", default="results")
    parser.add_argument(
        "--include-fallback",
        action="store_true",
        help="Include synthetic/fallback runs in the aggregate table.",
    )
    args = parser.parse_args()
    results_root = Path(args.results_root)

    rows = []
    for summary_path in results_root.glob("*/summary.json"):
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        if bool(summary.get("fallback_used", False)) and not args.include_fallback:
            continue
        rows.append(summary)

    frame = pd.DataFrame(rows)
    out_csv = results_root / "summary.csv"
    frame.to_csv(out_csv, index=False)
    metric = "test_accuracy_at_best_val" if "test_accuracy_at_best_val" in frame.columns else "best_accuracy"
    if metric in frame.columns:
        plot_result_bar(out_csv, results_root / "summary_bar.png", metric=metric)
    print(frame.to_string(index=False) if not frame.empty else "No runs found.")


if __name__ == "__main__":
    main()
