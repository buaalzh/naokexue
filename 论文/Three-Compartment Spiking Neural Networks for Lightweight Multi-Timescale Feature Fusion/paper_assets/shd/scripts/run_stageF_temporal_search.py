from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
STAGEE_SUMMARY = ROOT / "paper_assets" / "shd" / "summaries" / "stageE_extended_host_frontend_search.csv"
STAGEF_SUMMARY = ROOT / "paper_assets" / "shd" / "summaries" / "stageF_temporal_search.csv"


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


def load_best_stagee_row() -> dict[str, str] | None:
    if not STAGEE_SUMMARY.exists():
        return None
    with STAGEE_SUMMARY.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    full_rows = [row for row in rows if row.get("stage") == "full_confirm" and row.get("returncode") == "0"]
    if not full_rows:
        return None
    return max(full_rows, key=lambda row: float(row["best_val_acc"]))


def summarize_run(run_dir: Path) -> dict[str, float]:
    import json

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
    STAGEF_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "tag",
        "run_name",
        "stage",
        "T",
        "sample_duration_ms",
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
    with STAGEF_SUMMARY.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    wait_for_pid(args.wait_pid)

    stagee_best = load_best_stagee_row()
    if stagee_best is None:
        base_frontend = {
            "input_frontend_type": "identity",
            "feature_dim": "700",
            "input_norm_type": "none",
            "spike_encoding": "count",
            "best_val_acc": "0",
            "best_test_acc": "0",
        }
    else:
        base_frontend = stagee_best

    best_val = float(base_frontend["best_val_acc"])
    best_test = float(base_frontend["best_test_acc"])
    if best_val >= 70.0 and best_test >= 65.0:
        STAGEF_SUMMARY.write_text(
            f"Skipped stageF temporal search because stageE was already strong enough: best_val={best_val:.4f}, best_test={best_test:.4f}\n",
            encoding="utf-8",
        )
        return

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
        "--input_frontend_type",
        str(base_frontend["input_frontend_type"]),
        "--feature_dim",
        str(base_frontend["feature_dim"]),
        "--input_norm_type",
        str(base_frontend["input_norm_type"]),
        "--spike_encoding",
        str(base_frontend["spike_encoding"]),
    ]

    candidates = [
        {"tag": "t064_fixed1000", "T": "64", "sample_duration_ms": "1000"},
        {"tag": "t064_adaptive", "T": "64", "sample_duration_ms": "none"},
        {"tag": "t128_fixed1000", "T": "128", "sample_duration_ms": "1000"},
        {"tag": "t128_adaptive", "T": "128", "sample_duration_ms": "none"},
    ]

    rows: list[dict[str, object]] = []
    for candidate in candidates:
        run_dir = f"runs/shdF_temporal_{candidate['tag']}_seed0"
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
            "--T",
            candidate["T"],
            "--sample_duration_ms",
            candidate["sample_duration_ms"],
        ]
        code = run_train(run_dir, exp_args)
        row = {
            "tag": candidate["tag"],
            "run_name": Path(run_dir).name,
            "stage": "short_screen",
            "T": candidate["T"],
            "sample_duration_ms": candidate["sample_duration_ms"],
            "input_frontend_type": base_frontend["input_frontend_type"],
            "feature_dim": base_frontend["feature_dim"],
            "input_norm_type": base_frontend["input_norm_type"],
            "spike_encoding": base_frontend["spike_encoding"],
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
    full_run_dir = f"runs/shdF_temporal_best_{best_row['tag']}_full_seed0"
    full_args = common + [
        "--save_dir",
        f".\\{full_run_dir}",
        "--epochs",
        "40",
        "--T",
        str(best_row["T"]),
        "--sample_duration_ms",
        str(best_row["sample_duration_ms"]),
    ]
    code = run_train(full_run_dir, full_args)
    full_row = {
        "tag": str(best_row["tag"]),
        "run_name": Path(full_run_dir).name,
        "stage": "full_confirm",
        "T": best_row["T"],
        "sample_duration_ms": best_row["sample_duration_ms"],
        "input_frontend_type": base_frontend["input_frontend_type"],
        "feature_dim": base_frontend["feature_dim"],
        "input_norm_type": base_frontend["input_norm_type"],
        "spike_encoding": base_frontend["spike_encoding"],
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
