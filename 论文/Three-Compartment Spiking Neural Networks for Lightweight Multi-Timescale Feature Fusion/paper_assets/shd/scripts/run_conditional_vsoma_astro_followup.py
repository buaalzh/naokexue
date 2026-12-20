from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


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


def best_metrics(run_dir: Path) -> tuple[float, float]:
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    best = max(history, key=lambda row: row.get("val_acc", float("-inf")))
    return float(best["val_acc"]), float(best["test_acc"])


def should_follow_up(baseline_dir: Path, candidate_dir: Path) -> bool:
    if not baseline_dir.joinpath("history.json").exists():
        return False
    if not candidate_dir.joinpath("history.json").exists():
        return False
    base_val, base_test = best_metrics(baseline_dir)
    cand_val, cand_test = best_metrics(candidate_dir)
    return (cand_val >= base_val - 0.25) and (cand_test >= base_test)


def run_experiment(run_dir: str, args: list[str]) -> int:
    target_dir = ROOT / run_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    with (target_dir / "queue_stdout.log").open("w", encoding="utf-8") as out_handle, (
        target_dir / "queue_stderr.log"
    ).open("w", encoding="utf-8") as err_handle:
        proc = subprocess.run(
            [sys.executable, "-u", "train_shd_host.py", *args],
            cwd=ROOT,
            stdout=out_handle,
            stderr=err_handle,
        )
    return proc.returncode


def build_candidate_commands(kind: str, seed: int) -> tuple[str, list[str]]:
    base_name = f"runs/shdC_{kind}_vsoma_t064_h384_fs05_ss05_seed{seed}"
    args = [
        "--data_root",
        ".\\data",
        "--save_dir",
        f".\\{base_name}",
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
        "--spike_encoding",
        "count",
        "--input_frontend_type",
        "identity",
        "--input_norm_type",
        "none",
        "--readout_mode",
        "compartment_fusion",
        "--compartment_fusion_state_mode",
        "v_soma_only",
        "--normalize_compartment_fusion_features",
        "--shd_fast_input_scale",
        "0.5",
        "--shd_slow_input_scale",
        "0.5",
        "--train_with_astro",
    ]
    if kind == "proxy":
        args.append("--astro_use_internal_proxies")
    return base_name, args


def main() -> None:
    args = parse_args()
    wait_for_pid(args.wait_pid)

    followup_plan: list[tuple[str, int]] = []
    if should_follow_up(
        ROOT / "runs" / "shdC_spike_screen_t064_h384_fs05_ss05_seed0",
        ROOT / "runs" / "shdC_spike_vsoma_t064_h384_fs05_ss05_seed0",
    ):
        followup_plan.extend([("spike", 1), ("spike", 2)])
    if should_follow_up(
        ROOT / "runs" / "shdC_proxy_screen_t064_h384_fs05_ss05_seed0",
        ROOT / "runs" / "shdC_proxy_vsoma_t064_h384_fs05_ss05_seed0",
    ):
        followup_plan.extend([("proxy", 1), ("proxy", 2)])

    log_path = ROOT / "paper_assets" / "shd" / "summaries" / "conditional_vsoma_astro_followup.log"
    lines: list[str] = []
    if not followup_plan:
        lines.append("No conditional vsoma astro follow-up scheduled.")
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run([sys.executable, "paper_assets/shd/scripts/build_shd_paper_assets.py"], cwd=ROOT, check=False)
        return

    for kind, seed in followup_plan:
        run_dir, exp_args = build_candidate_commands(kind, seed)
        lines.append(f"START {run_dir}")
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        code = run_experiment(run_dir, exp_args)
        lines.append(f"END {run_dir} returncode={code}")
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if code != 0:
            break

    subprocess.run([sys.executable, "paper_assets/shd/scripts/build_shd_paper_assets.py"], cwd=ROOT, check=False)


if __name__ == "__main__":
    main()
