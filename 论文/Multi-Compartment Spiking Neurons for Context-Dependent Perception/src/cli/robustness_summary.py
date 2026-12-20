from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate saved robustness csv files into one summary table.")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--include-fallback",
        action="store_true",
        help="Include robustness rows from synthetic/fallback runs.",
    )
    args = parser.parse_args()

    results_root = Path(args.results_root)
    fallback_by_run: dict[str, bool] = {}
    for summary_path in results_root.glob("*/summary.json"):
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        fallback_by_run[summary_path.parent.name] = bool(summary.get("fallback_used", False))

    frames = []
    for path in sorted(results_root.glob("*/artifacts/robustness_*.csv")):
        run_name = path.parents[1].name
        fallback_used = fallback_by_run.get(run_name)
        if fallback_used is None:
            continue
        if fallback_used and not args.include_fallback:
            continue
        frame = pd.read_csv(path)
        frame["source_file"] = str(path.relative_to(results_root))
        frame["fallback_used"] = fallback_used
        frames.append(frame)

    if not frames:
        print("[]")
        return

    summary = pd.concat(frames, ignore_index=True)
    output_rows = []
    for (run_dir, perturbation), group in summary.groupby(["run_dir", "perturbation"], dropna=False):
        group = group.sort_values("strength")
        clean_accuracy = float(group.iloc[0]["accuracy"])
        clean_energy = float(group.iloc[0]["energy_proxy"])
        for _, row in group.iterrows():
            run_name = Path(str(row["run_dir"])).name
            output_rows.append(
                {
                    **row.to_dict(),
                    "run_name": run_name,
                    "accuracy_drop": clean_accuracy - float(row["accuracy"]),
                    "relative_accuracy_drop": (clean_accuracy - float(row["accuracy"])) / max(clean_accuracy, 1e-8),
                    "energy_change": float(row["energy_proxy"]) - clean_energy,
                }
            )

    output = pd.DataFrame(output_rows)
    output_path = Path(args.output) if args.output else results_root / "robustness_summary.csv"
    output.to_csv(output_path, index=False)
    print(json.dumps(output.head(20).to_dict(orient="records"), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
