from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SUMMARY_PATH = ROOT / "paper_assets" / "shd" / "summaries" / "stageE_extended_host_frontend_search.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-pid", type=int, required=True)
    return parser.parse_args()


def wait_for_pid(pid: int) -> None:
    while True:
        result = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ exit 0 }} else {{ exit 1 }}",
            ],
            cwd=ROOT,
        )
        if result.returncode != 0:
            return
        time.sleep(20)


def summarize_run(run_dir: Path) -> dict[str, float]:
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    best = max(history, key=lambda row: row.get("val_acc", float("-inf")))
    last = history[-1]
    return {
        "epochs_total": len(history),
        "best_epoch": float(best["epoch"]),
        "best_val_acc": float(best["val_acc"]),
        "best_test_acc": float(best["test_acc"]),
        "last_val_acc": float(last["val_acc"]),
        "last_test_acc": float(last["test_acc"]),
    }


def run_train(run_dir: str, args: list[str]) -> int:
    target = ROOT / run_dir
    target.mkdir(parents=True, exist_ok=True)
    with (target / "queue_stdout.log").open("w", encoding="utf-8") as out_handle, (
        target / "queue_stderr.log"
    ).open("w", encoding="utf-8") as err_handle:
        proc = subprocess.run(
            [sys.executable, "-u", "train_shd_host.py", *args],
            cwd=ROOT,
            stdout=out_handle,
            stderr=err_handle,
        )
    return proc.returncode


def write_rows(rows: list[dict[str, object]]) -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "tag",
        "run_name",
        "stage",
        "input_frontend_type",
        "feature_dim",
        "input_norm_type",
        "spike_encoding",
        "returncode",
        "epochs_total",
        "best_epoch",
        "best_val_acc",
        "best_test_acc",
        "last_val_acc",
        "last_test_acc",
    ]
    with SUMMARY_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    wait_for_pid(args.wait_pid)

    common = [
        "--data_root",
        ".\\data",
        "--batch_size",
        "128",
        "--num_workers",
        "0",
        "--device",
        "cuda",
        "--seed",
        "0",
        "--hidden_dim",
        "384",
        "--T",
        "64",
        "--sample_duration_ms",
        "1000",
        "--readout_mode",
        "compartment_fusion",
        "--compartment_fusion_state_mode",
        "all",
        "--normalize_compartment_fusion_features",
        "--shd_fast_input_scale",
        "0.5",
        "--shd_slow_input_scale",
        "0.5",
        "--no_eval_with_astro",
    ]

    candidates = [
        {
            "tag": "identity_count_none_f700",
            "input_frontend_type": "identity",
            "feature_dim": "700",
            "input_norm_type": "none",
            "spike_encoding": "count",
        },
        {
            "tag": "identity_binary_none_f700",
            "input_frontend_type": "identity",
            "feature_dim": "700",
            "input_norm_type": "none",
            "spike_encoding": "binary",
        },
        {
            "tag": "linear_count_none_f384",
            "input_frontend_type": "linear",
            "feature_dim": "384",
            "input_norm_type": "none",
            "spike_encoding": "count",
        },
        {
            "tag": "linear_count_layernorm_f384",
            "input_frontend_type": "linear",
            "feature_dim": "384",
            "input_norm_type": "layernorm",
            "spike_encoding": "count",
        },
        {
            "tag": "linear_count_none_f256",
            "input_frontend_type": "linear",
            "feature_dim": "256",
            "input_norm_type": "none",
            "spike_encoding": "count",
        },
        {
            "tag": "linear_count_layernorm_f256",
            "input_frontend_type": "linear",
            "feature_dim": "256",
            "input_norm_type": "layernorm",
            "spike_encoding": "count",
        },
    ]

    rows: list[dict[str, object]] = []
    for candidate in candidates:
        run_dir = f"runs/shdE_host_frontier_{candidate['tag']}_seed0"
        exp_args = common + [
            "--save_dir",
            f".\\{run_dir}",
            "--epochs",
            "6",
            "--train_subset_size",
            "2048",
            "--val_subset_size",
            "256",
            "--test_subset_size",
            "256",
            "--input_frontend_type",
            candidate["input_frontend_type"],
            "--feature_dim",
            candidate["feature_dim"],
            "--input_norm_type",
            candidate["input_norm_type"],
            "--spike_encoding",
            candidate["spike_encoding"],
        ]
        code = run_train(run_dir, exp_args)
        row = {
            "tag": candidate["tag"],
            "run_name": Path(run_dir).name,
            "stage": "short_screen",
            "input_frontend_type": candidate["input_frontend_type"],
            "feature_dim": candidate["feature_dim"],
            "input_norm_type": candidate["input_norm_type"],
            "spike_encoding": candidate["spike_encoding"],
            "returncode": code,
            "epochs_total": None,
            "best_epoch": None,
            "best_val_acc": None,
            "best_test_acc": None,
            "last_val_acc": None,
            "last_test_acc": None,
        }
        if code == 0:
            row.update(summarize_run(ROOT / run_dir))
        rows.append(row)
        write_rows(rows)
        if code != 0:
            return

    best_row = max(rows, key=lambda row: float(row["best_val_acc"]))
    full_run_dir = f"runs/shdE_host_frontier_best_{best_row['tag']}_full_seed0"
    full_args = common + [
        "--save_dir",
        f".\\{full_run_dir}",
        "--epochs",
        "40",
        "--input_frontend_type",
        str(best_row["input_frontend_type"]),
        "--feature_dim",
        str(best_row["feature_dim"]),
        "--input_norm_type",
        str(best_row["input_norm_type"]),
        "--spike_encoding",
        str(best_row["spike_encoding"]),
    ]
    code = run_train(full_run_dir, full_args)
    full_row = {
        "tag": str(best_row["tag"]),
        "run_name": Path(full_run_dir).name,
        "stage": "full_confirm",
        "input_frontend_type": best_row["input_frontend_type"],
        "feature_dim": best_row["feature_dim"],
        "input_norm_type": best_row["input_norm_type"],
        "spike_encoding": best_row["spike_encoding"],
        "returncode": code,
        "epochs_total": None,
        "best_epoch": None,
        "best_val_acc": None,
        "best_test_acc": None,
        "last_val_acc": None,
        "last_test_acc": None,
    }
    if code == 0:
        full_row.update(summarize_run(ROOT / full_run_dir))
    rows.append(full_row)
    write_rows(rows)
    subprocess.run([sys.executable, "paper_assets/shd/scripts/build_shd_paper_assets.py"], cwd=ROOT, check=False)


if __name__ == "__main__":
    main()
