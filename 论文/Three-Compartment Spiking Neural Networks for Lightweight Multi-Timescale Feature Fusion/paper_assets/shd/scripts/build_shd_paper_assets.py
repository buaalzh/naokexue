from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]
ASSET_ROOT = ROOT / "paper_assets" / "shd"
SUMMARY_DIR = ASSET_ROOT / "summaries"
FIGURE_DIR = ASSET_ROOT / "figures"
TABLE_DIR = ASSET_ROOT / "tables"


@dataclass
class RunSummary:
    run_name: str
    save_dir: str
    exists: bool
    seed: int | None = None
    T: int | None = None
    hidden_dim: int | None = None
    fast_scale: float | None = None
    slow_scale: float | None = None
    readout_mode: str | None = None
    state_mode: str | None = None
    normalize_fusion: bool | None = None
    train_with_astro: bool | None = None
    astro_use_internal_proxies: bool | None = None
    astro_init_gain: float | None = None
    target_epochs: int | None = None
    epochs_total: int | None = None
    complete: bool | None = None
    best_epoch: int | None = None
    best_val_acc: float | None = None
    best_test_acc: float | None = None
    last_train_acc: float | None = None
    last_val_acc: float | None = None
    last_test_acc: float | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "run_name": self.run_name,
            "save_dir": self.save_dir,
            "exists": self.exists,
            "seed": self.seed,
            "T": self.T,
            "hidden_dim": self.hidden_dim,
            "fast_scale": self.fast_scale,
            "slow_scale": self.slow_scale,
            "readout_mode": self.readout_mode,
            "state_mode": self.state_mode,
            "normalize_fusion": self.normalize_fusion,
            "train_with_astro": self.train_with_astro,
            "astro_use_internal_proxies": self.astro_use_internal_proxies,
            "astro_init_gain": self.astro_init_gain,
            "target_epochs": self.target_epochs,
            "epochs_total": self.epochs_total,
            "complete": self.complete,
            "best_epoch": self.best_epoch,
            "best_val_acc": self.best_val_acc,
            "best_test_acc": self.best_test_acc,
            "last_train_acc": self.last_train_acc,
            "last_val_acc": self.last_val_acc,
            "last_test_acc": self.last_test_acc,
        }


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def argmax_epoch(history: list[dict], key: str) -> dict:
    return max(history, key=lambda row: row.get(key, float("-inf")))


def summarize_run(run_dir: Path) -> RunSummary:
    history_path = run_dir / "history.json"
    config_path = run_dir / "config.json"
    if not history_path.exists() or not config_path.exists():
        return RunSummary(run_name=run_dir.name, save_dir=str(run_dir), exists=False)

    history = load_json(history_path)
    config = load_json(config_path)
    best = argmax_epoch(history, "val_acc")
    last = history[-1]
    return RunSummary(
        run_name=run_dir.name,
        save_dir=str(run_dir),
        exists=True,
        seed=config.get("seed"),
        T=config.get("T"),
        hidden_dim=config.get("hidden_dim"),
        fast_scale=config.get("shd_fast_input_scale"),
        slow_scale=config.get("shd_slow_input_scale"),
        readout_mode=config.get("readout_mode"),
        state_mode=config.get("compartment_fusion_state_mode"),
        normalize_fusion=config.get("normalize_compartment_fusion_features"),
        train_with_astro=config.get("train_with_astro"),
        astro_use_internal_proxies=config.get("astro_use_internal_proxies"),
        astro_init_gain=config.get("astro_init_gain"),
        target_epochs=config.get("epochs"),
        epochs_total=len(history),
        complete=len(history) >= int(config.get("epochs", len(history))),
        best_epoch=best.get("epoch"),
        best_val_acc=best.get("val_acc"),
        best_test_acc=best.get("test_acc"),
        last_train_acc=last.get("train_acc"),
        last_val_acc=last.get("val_acc"),
        last_test_acc=last.get("test_acc"),
    )


def load_history(run_dir: Path) -> list[dict]:
    return load_json(run_dir / "history.json")


def ensure_dirs() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def float_or_none(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.4f}"


def sample_std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return statistics.stdev(values)


def make_main_regime_rows(regime_map: dict[str, list[Path]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for regime, run_dirs in regime_map.items():
        for run_dir in run_dirs:
            summary = summarize_run(run_dir)
            row = summary.as_dict()
            row["regime"] = regime
            rows.append(row)
    return rows


def make_agg_rows(rows: list[dict[str, object]], group_key: str = "regime") -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        if not row.get("exists") or not row.get("complete"):
            continue
        grouped.setdefault(str(row[group_key]), []).append(row)

    agg_rows: list[dict[str, object]] = []
    for key, items in grouped.items():
        best_vals = [float(item["best_val_acc"]) for item in items if item.get("best_val_acc") is not None]
        best_tests = [float(item["best_test_acc"]) for item in items if item.get("best_test_acc") is not None]
        last_vals = [float(item["last_val_acc"]) for item in items if item.get("last_val_acc") is not None]
        last_tests = [float(item["last_test_acc"]) for item in items if item.get("last_test_acc") is not None]
        agg_rows.append(
            {
                group_key: key,
                "n": len(items),
                "best_val_mean": statistics.mean(best_vals),
                "best_val_std": sample_std(best_vals),
                "best_test_mean": statistics.mean(best_tests),
                "best_test_std": sample_std(best_tests),
                "last_val_mean": statistics.mean(last_vals),
                "last_val_std": sample_std(last_vals),
                "last_test_mean": statistics.mean(last_tests),
                "last_test_std": sample_std(last_tests),
            }
        )
    return agg_rows


def plot_curve_comparison(run_map: dict[str, Path], metric: str, output_path: Path, title: str, ylabel: str) -> None:
    plt.figure(figsize=(8, 5))
    for label, run_dir in run_map.items():
        history_path = run_dir / "history.json"
        if not history_path.exists():
            continue
        history = load_history(run_dir)
        xs = [row["epoch"] for row in history]
        ys = [row[metric] for row in history]
        plt.plot(xs, ys, label=label, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_bar_with_error(
    labels: list[str],
    values: list[float],
    errors: list[float],
    output_path: Path,
    title: str,
    ylabel: str,
    rotation: int = 0,
) -> None:
    plt.figure(figsize=(8, 5))
    xs = range(len(labels))
    plt.bar(xs, values, yerr=errors, capsize=5, color="#4C78A8")
    plt.xticks(list(xs), labels, rotation=rotation)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_simple_bar(
    labels: list[str],
    values: list[float],
    output_path: Path,
    title: str,
    ylabel: str,
    rotation: int = 0,
) -> None:
    plt.figure(figsize=(9, 5))
    xs = range(len(labels))
    plt.bar(xs, values, color="#72B7B2")
    plt.xticks(list(xs), labels, rotation=rotation)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_screening_tables() -> None:
    th_rows = load_csv_rows(SUMMARY_DIR / "stageA_host_screen_th.csv")
    scale_rows = load_csv_rows(SUMMARY_DIR / "stageA_host_screen_scale.csv")
    if th_rows:
        best_th = sorted(th_rows, key=lambda row: float(row["best_val_acc"]), reverse=True)
        write_csv(
            TABLE_DIR / "host_screen_th_ranked.csv",
            best_th,
            list(best_th[0].keys()),
        )
    if scale_rows:
        best_scale = sorted(scale_rows, key=lambda row: float(row["best_val_acc"]), reverse=True)
        write_csv(
            TABLE_DIR / "host_screen_scale_ranked.csv",
            best_scale,
            list(best_scale[0].keys()),
        )


def build_extended_frontend_outputs() -> None:
    stagee_rows = load_csv_rows(SUMMARY_DIR / "stageE_extended_host_frontend_search.csv")
    if not stagee_rows:
        return
    write_csv(
        TABLE_DIR / "stageE_extended_host_frontend_search.csv",
        stagee_rows,
        list(stagee_rows[0].keys()),
    )
    short_rows = [row for row in stagee_rows if row.get("stage") == "short_screen" and row.get("returncode") == "0"]
    if short_rows:
        ranked = sorted(short_rows, key=lambda row: float(row["best_val_acc"]), reverse=True)
        write_csv(
            TABLE_DIR / "stageE_extended_host_frontend_search_ranked.csv",
            ranked,
            list(ranked[0].keys()),
        )
        plot_simple_bar(
            [row["tag"] for row in ranked],
            [float(row["best_val_acc"]) for row in ranked],
            FIGURE_DIR / "stageE_extended_host_frontend_short_screen_best_val.png",
            title="Extended host-only frontend search on SHD",
            ylabel="Validation accuracy (%)",
            rotation=20,
        )


def build_temporal_search_outputs() -> None:
    stagef_rows = load_csv_rows(SUMMARY_DIR / "stageF_temporal_search.csv")
    if not stagef_rows:
        return
    write_csv(
        TABLE_DIR / "stageF_temporal_search.csv",
        stagef_rows,
        list(stagef_rows[0].keys()),
    )
    short_rows = [row for row in stagef_rows if row.get("stage") == "short_screen" and row.get("returncode") == "0"]
    if short_rows:
        ranked = sorted(short_rows, key=lambda row: float(row["best_val_acc"]), reverse=True)
        write_csv(
            TABLE_DIR / "stageF_temporal_search_ranked.csv",
            ranked,
            list(ranked[0].keys()),
        )
        plot_simple_bar(
            [row["tag"] for row in ranked],
            [float(row["best_val_acc"]) for row in ranked],
            FIGURE_DIR / "stageF_temporal_short_screen_best_val.png",
            title="Temporal binning search on SHD host-only model",
            ylabel="Validation accuracy (%)",
            rotation=20,
        )


def build_main_and_candidate_outputs() -> None:
    main_regime_map = {
        "host_only_all": [
            ROOT / "runs" / "shdA_host_full_t064_h384_fs05_ss05_seed0",
            ROOT / "runs" / "shdB_host_best_t064_h384_fs05_ss05_seed1",
            ROOT / "runs" / "shdB_host_best_t064_h384_fs05_ss05_seed2",
        ],
        "spike_only_all": [
            ROOT / "runs" / "shdC_spike_screen_t064_h384_fs05_ss05_seed0",
            ROOT / "runs" / "shdC_spike_best_t064_h384_fs05_ss05_seed1",
            ROOT / "runs" / "shdC_spike_best_t064_h384_fs05_ss05_seed2",
        ],
        "proxy_all": [
            ROOT / "runs" / "shdC_proxy_screen_t064_h384_fs05_ss05_seed0",
            ROOT / "runs" / "shdC_proxy_best_t064_h384_fs05_ss05_seed1",
            ROOT / "runs" / "shdC_proxy_best_t064_h384_fs05_ss05_seed2",
        ],
    }
    main_rows = make_main_regime_rows(main_regime_map)
    fieldnames = [
        "regime",
        "run_name",
        "save_dir",
        "exists",
        "seed",
        "T",
        "hidden_dim",
        "fast_scale",
        "slow_scale",
        "readout_mode",
        "state_mode",
        "normalize_fusion",
        "train_with_astro",
        "astro_use_internal_proxies",
        "astro_init_gain",
        "target_epochs",
        "epochs_total",
        "complete",
        "best_epoch",
        "best_val_acc",
        "best_test_acc",
        "last_train_acc",
        "last_val_acc",
        "last_test_acc",
    ]
    write_csv(TABLE_DIR / "main_regimes_per_seed.csv", main_rows, fieldnames)
    agg_rows = make_agg_rows(main_rows)
    write_csv(
        TABLE_DIR / "main_regimes_agg.csv",
        agg_rows,
        [
            "regime",
            "n",
            "best_val_mean",
            "best_val_std",
            "best_test_mean",
            "best_test_std",
            "last_val_mean",
            "last_val_std",
            "last_test_mean",
            "last_test_std",
        ],
    )

    host_candidate_map = {
        "host_all": [
            ROOT / "runs" / "shdA_host_full_t064_h384_fs05_ss05_seed0",
            ROOT / "runs" / "shdB_host_best_t064_h384_fs05_ss05_seed1",
            ROOT / "runs" / "shdB_host_best_t064_h384_fs05_ss05_seed2",
        ],
        "host_v_soma_only": [
            ROOT / "runs" / "shdD_state_vsoma_t064_h384_seed0",
            ROOT / "runs" / "shdB_host_vsoma_t064_h384_fs05_ss05_seed1",
            ROOT / "runs" / "shdB_host_vsoma_t064_h384_fs05_ss05_seed2",
        ],
    }
    candidate_rows = make_main_regime_rows(host_candidate_map)
    for row in candidate_rows:
        row["candidate"] = row.pop("regime")
    write_csv(
        TABLE_DIR / "host_candidate_per_seed.csv",
        candidate_rows,
        [
            "candidate",
            "run_name",
            "save_dir",
            "exists",
            "seed",
            "T",
            "hidden_dim",
            "fast_scale",
            "slow_scale",
            "readout_mode",
            "state_mode",
            "normalize_fusion",
            "train_with_astro",
            "astro_use_internal_proxies",
            "astro_init_gain",
            "target_epochs",
            "epochs_total",
            "complete",
            "best_epoch",
            "best_val_acc",
            "best_test_acc",
            "last_train_acc",
            "last_val_acc",
            "last_test_acc",
        ],
    )
    candidate_agg = make_agg_rows(candidate_rows, group_key="candidate")
    write_csv(
        TABLE_DIR / "host_candidate_agg.csv",
        candidate_agg,
        [
            "candidate",
            "n",
            "best_val_mean",
            "best_val_std",
            "best_test_mean",
            "best_test_std",
            "last_val_mean",
            "last_val_std",
            "last_test_mean",
            "last_test_std",
        ],
    )

    plot_curve_comparison(
        {
            "Host-only": ROOT / "runs" / "shdA_host_full_t064_h384_fs05_ss05_seed0",
            "Spike-only astro": ROOT / "runs" / "shdC_spike_screen_t064_h384_fs05_ss05_seed0",
            "Proxy astro": ROOT / "runs" / "shdC_proxy_screen_t064_h384_fs05_ss05_seed0",
        },
        metric="val_acc",
        output_path=FIGURE_DIR / "main_regimes_seed0_val_curves.png",
        title="Seed-0 validation accuracy for main SHD regimes",
        ylabel="Validation accuracy (%)",
    )
    plot_curve_comparison(
        {
            "Host-only": ROOT / "runs" / "shdA_host_full_t064_h384_fs05_ss05_seed0",
            "Spike-only astro": ROOT / "runs" / "shdC_spike_screen_t064_h384_fs05_ss05_seed0",
            "Proxy astro": ROOT / "runs" / "shdC_proxy_screen_t064_h384_fs05_ss05_seed0",
        },
        metric="test_acc",
        output_path=FIGURE_DIR / "main_regimes_seed0_test_curves.png",
        title="Seed-0 test accuracy for main SHD regimes",
        ylabel="Test accuracy (%)",
    )
    plot_curve_comparison(
        {
            "Fusion(all)": ROOT / "runs" / "shdA_host_full_t064_h384_fs05_ss05_seed0",
            "Fusion(v_soma_only)": ROOT / "runs" / "shdD_state_vsoma_t064_h384_seed0",
        },
        metric="val_acc",
        output_path=FIGURE_DIR / "host_candidate_seed0_val_curves.png",
        title="Seed-0 validation accuracy: host readout candidates",
        ylabel="Validation accuracy (%)",
    )
    plot_curve_comparison(
        {
            "Fusion(all)": ROOT / "runs" / "shdA_host_full_t064_h384_fs05_ss05_seed0",
            "Fusion(v_soma_only)": ROOT / "runs" / "shdD_state_vsoma_t064_h384_seed0",
        },
        metric="test_acc",
        output_path=FIGURE_DIR / "host_candidate_seed0_test_curves.png",
        title="Seed-0 test accuracy: host readout candidates",
        ylabel="Test accuracy (%)",
    )

    if agg_rows:
        labels = [row["regime"] for row in agg_rows]
        values = [float(row["best_test_mean"]) for row in agg_rows]
        errors = [float(row["best_test_std"]) for row in agg_rows]
        plot_bar_with_error(
            labels,
            values,
            errors,
            FIGURE_DIR / "main_regimes_best_test_mean_std.png",
            title="Main SHD regimes: test accuracy at best-val checkpoint",
            ylabel="Test accuracy (%)",
            rotation=12,
        )

    if candidate_agg:
        labels = [row["candidate"] for row in candidate_agg]
        values = [float(row["best_test_mean"]) for row in candidate_agg]
        errors = [float(row["best_test_std"]) for row in candidate_agg]
        plot_bar_with_error(
            labels,
            values,
            errors,
            FIGURE_DIR / "host_candidate_best_test_mean_std.png",
            title="Host-only readout candidates: test accuracy at best-val checkpoint",
            ylabel="Test accuracy (%)",
            rotation=12,
        )


def build_ablation_outputs() -> None:
    ablation_run_map = {
        "fusion_all_baseline": ROOT / "runs" / "shdA_host_full_t064_h384_fs05_ss05_seed0",
        "fusion_v_soma_only": ROOT / "runs" / "shdD_state_vsoma_t064_h384_seed0",
        "readout_voltage_sum": ROOT / "runs" / "shdD_readout_voltage_sum_t064_h384_seed0",
        "fusion_norm_off": ROOT / "runs" / "shdD_norm_off_t064_h384_fs05_ss05_seed0",
        "scale_0p1": ROOT / "runs" / "shdD_scale01_t064_h384_fs01_ss01_seed0",
        "state_v_dist_only": ROOT / "runs" / "shdD_state_vdist_t064_h384_seed0",
        "state_ca_only": ROOT / "runs" / "shdD_state_ca_t064_h384_seed0",
        "state_spike_count_only": ROOT / "runs" / "shdD_state_spkcount_t064_h384_seed0",
    }
    rows: list[dict[str, object]] = []
    for tag, run_dir in ablation_run_map.items():
        row = summarize_run(run_dir).as_dict()
        row["tag"] = tag
        rows.append(row)
    write_csv(
        TABLE_DIR / "ablations_core.csv",
        rows,
        [
            "tag",
            "run_name",
            "save_dir",
            "exists",
            "seed",
            "T",
            "hidden_dim",
            "fast_scale",
            "slow_scale",
            "readout_mode",
            "state_mode",
            "normalize_fusion",
            "train_with_astro",
            "astro_use_internal_proxies",
            "astro_init_gain",
            "target_epochs",
            "epochs_total",
            "complete",
            "best_epoch",
            "best_val_acc",
            "best_test_acc",
            "last_train_acc",
            "last_val_acc",
            "last_test_acc",
        ],
    )

    state_labels: list[str] = []
    state_values: list[float] = []
    for tag in [
        "fusion_all_baseline",
        "fusion_v_soma_only",
        "state_v_dist_only",
        "state_ca_only",
        "state_spike_count_only",
    ]:
        row = next((item for item in rows if item["tag"] == tag and item["exists"]), None)
        if row is None:
            continue
        state_labels.append(str(tag))
        state_values.append(float(row["best_test_acc"]))
    if state_labels:
        plot_simple_bar(
            state_labels,
            state_values,
            FIGURE_DIR / "ablation_state_modes_best_test.png",
            title="State-source ablation on SHD host-only model",
            ylabel="Test accuracy (%)",
            rotation=18,
        )

    misc_labels: list[str] = []
    misc_values: list[float] = []
    for tag in [
        "fusion_all_baseline",
        "readout_voltage_sum",
        "fusion_norm_off",
        "scale_0p1",
    ]:
        row = next((item for item in rows if item["tag"] == tag and item["exists"]), None)
        if row is None:
            continue
        misc_labels.append(str(tag))
        misc_values.append(float(row["best_test_acc"]))
    if misc_labels:
        plot_simple_bar(
            misc_labels,
            misc_values,
            FIGURE_DIR / "ablation_readout_norm_scale_best_test.png",
            title="Readout and working-point ablations on SHD host-only model",
            ylabel="Test accuracy (%)",
            rotation=18,
        )


def build_markdown_seed0_snapshot() -> None:
    candidate_rows = load_csv_rows(TABLE_DIR / "host_candidate_per_seed.csv")
    agg_rows = load_csv_rows(TABLE_DIR / "main_regimes_agg.csv")
    lines = [
        "# SHD Auto Snapshot",
        "",
        "This file is generated from completed run directories and is intended as a quick machine-readable checkpoint.",
        "",
        "## Host candidates",
        "",
        "| candidate | seed | exists | best_val_acc | best_test_acc | last_test_acc |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in candidate_rows:
        lines.append(
            "| {candidate} | {seed} | {exists} | {best_val_acc} | {best_test_acc} | {last_test_acc} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Main regime aggregates",
            "",
            "| regime | n | best_val_mean | best_test_mean | best_test_std |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in agg_rows:
        lines.append(
            "| {regime} | {n} | {best_val_mean} | {best_test_mean} | {best_test_std} |".format(
                **row
            )
        )
    (TABLE_DIR / "AUTO_SNAPSHOT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    build_screening_tables()
    build_extended_frontend_outputs()
    build_temporal_search_outputs()
    build_main_and_candidate_outputs()
    build_ablation_outputs()
    build_markdown_seed0_snapshot()
    print(f"Wrote SHD paper assets under {ASSET_ROOT}")


if __name__ == "__main__":
    main()
