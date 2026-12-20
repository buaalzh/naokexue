from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-pid", type=int, default=None)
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


def run_experiment(run_dir: str, args: list[str]) -> int:
    target_dir = ROOT / run_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = target_dir / "queue_stdout.log"
    stderr_path = target_dir / "queue_stderr.log"
    start = time.time()
    with stdout_path.open("w", encoding="utf-8") as out_handle, stderr_path.open(
        "w", encoding="utf-8"
    ) as err_handle:
        proc = subprocess.run(
            [sys.executable, "-u", "train_shd_host.py", *args],
            cwd=ROOT,
            stdout=out_handle,
            stderr=err_handle,
        )
    duration = time.time() - start
    (target_dir / "queue_status.txt").write_text(
        f"returncode={proc.returncode}\nduration_sec={duration:.1f}\n",
        encoding="utf-8",
    )
    return proc.returncode


def main() -> None:
    args = parse_args()
    if args.wait_pid is not None:
        wait_for_pid(args.wait_pid)

    experiments = [
        (
            "runs/shdB_host_vsoma_t064_h384_fs05_ss05_seed2",
            [
                "--data_root",
                ".\\data",
                "--save_dir",
                ".\\runs\\shdB_host_vsoma_t064_h384_fs05_ss05_seed2",
                "--epochs",
                "40",
                "--batch_size",
                "128",
                "--num_workers",
                "0",
                "--device",
                "cuda",
                "--seed",
                "2",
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
                "--no_eval_with_astro",
            ],
        ),
        (
            "runs/shdC_spike_vsoma_t064_h384_fs05_ss05_seed0",
            [
                "--data_root",
                ".\\data",
                "--save_dir",
                ".\\runs\\shdC_spike_vsoma_t064_h384_fs05_ss05_seed0",
                "--epochs",
                "40",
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
            ],
        ),
        (
            "runs/shdC_proxy_vsoma_t064_h384_fs05_ss05_seed0",
            [
                "--data_root",
                ".\\data",
                "--save_dir",
                ".\\runs\\shdC_proxy_vsoma_t064_h384_fs05_ss05_seed0",
                "--epochs",
                "40",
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
                "--astro_use_internal_proxies",
            ],
        ),
    ]

    queue_log = ROOT / "paper_assets" / "shd" / "summaries" / "vsoma_followup_queue.log"
    queue_log.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for run_dir, exp_args in experiments:
        lines.append(f"START {run_dir}")
        code = run_experiment(run_dir, exp_args)
        lines.append(f"END {run_dir} returncode={code}")
        queue_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if code != 0:
            break


if __name__ == "__main__":
    main()
