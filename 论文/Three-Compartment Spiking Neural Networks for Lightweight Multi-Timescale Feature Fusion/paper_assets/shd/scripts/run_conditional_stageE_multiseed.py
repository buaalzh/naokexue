from __future__ import annotations

import argparse
import csv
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


def load_best_full_confirm() -> dict[str, str] | None:
    if not SUMMARY_PATH.exists():
        return None
    with SUMMARY_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    full_rows = [row for row in rows if row.get("stage") == "full_confirm" and row.get("returncode") == "0"]
    if not full_rows:
        return None
    return max(full_rows, key=lambda row: float(row["best_val_acc"]))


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


def main() -> None:
    args = parse_args()
    wait_for_pid(args.wait_pid)

    best = load_best_full_confirm()
    log_path = ROOT / "paper_assets" / "shd" / "summaries" / "conditional_stageE_multiseed.log"
    if best is None:
        log_path.write_text("No completed stageE full_confirm row found.\n", encoding="utf-8")
        return

    best_val = float(best["best_val_acc"])
    best_test = float(best["best_test_acc"])
    if not (best_val >= 63.0 and best_test >= 55.0):
        log_path.write_text(
            f"StageE best config not strong enough for multiseed promotion. best_val={best_val:.4f} best_test={best_test:.4f}\n",
            encoding="utf-8",
        )
        subprocess.run([sys.executable, "paper_assets/shd/scripts/build_shd_paper_assets.py"], cwd=ROOT, check=False)
        return

    base_tag = best["tag"]
    input_frontend_type = best["input_frontend_type"]
    feature_dim = best["feature_dim"]
    input_norm_type = best["input_norm_type"]
    spike_encoding = best["spike_encoding"]

    lines = [f"Promoting stageE config {base_tag} to multiseed."]
    for seed in (1, 2):
        run_dir = f"runs/shdE_host_frontier_best_{base_tag}_full_seed{seed}"
        exp_args = [
            "--data_root",
            ".\\data",
            "--save_dir",
            f".\\{run_dir}",
            "--epochs",
            "40",
            "--batch_size",
            "128",
            "--num_workers",
            "0",
            "--device",
            "cuda",
            "--seed",
            str(seed),
            "--hidden_dim",
            "384",
            "--T",
            "64",
            "--sample_duration_ms",
            "1000",
            "--readout_mode",
            "compartment_fusion",
            "--compartment_fusion_state_mode",
            "v_soma_only",
            "--normalize_compartment_fusion_features",
            "--shd_fast_input_scale",
            "0.5",
            "--shd_slow_input_scale",
            "0.5",
            "--no_eval_with_astro",
            "--input_frontend_type",
            input_frontend_type,
            "--feature_dim",
            feature_dim,
            "--input_norm_type",
            input_norm_type,
            "--spike_encoding",
            spike_encoding,
        ]
        lines.append(f"START {run_dir}")
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        code = run_train(run_dir, exp_args)
        lines.append(f"END {run_dir} returncode={code}")
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if code != 0:
            break

    subprocess.run([sys.executable, "paper_assets/shd/scripts/build_shd_paper_assets.py"], cwd=ROOT, check=False)


if __name__ == "__main__":
    main()
