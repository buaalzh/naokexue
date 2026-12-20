from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from src.evaluators import perturb_model_weights, apply_perturbation
from src.trainers import ExperimentRunner


def _load_runner(run_dir: Path, checkpoint_name: str, device_override: str | None) -> ExperimentRunner:
    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config snapshot: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if device_override is not None:
        config.setdefault("training", {})["device"] = device_override
    seed = int(run_dir.name.split("_seed")[1].split("_")[0]) if "_seed" in run_dir.name else int(config["training"].get("seed", 7))
    runner = ExperimentRunner(config=config, seed=seed)
    checkpoint_path = run_dir / "checkpoints" / checkpoint_name
    payload = torch.load(checkpoint_path, map_location=runner.device)
    runner.model.load_state_dict(payload["model_state"])
    return runner


def _average_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {
        key: float(sum(row[key] for row in rows) / len(rows))
        for key in rows[0].keys()
    }


def evaluate_robustness(
    runner: ExperimentRunner,
    perturbation: str,
    strength: float,
) -> dict[str, float]:
    model_level = perturbation in {"weight_noise", "quantization"}
    collected: list[dict[str, float]] = []
    context = perturb_model_weights(runner.model, perturbation, strength) if model_level else perturb_model_weights(runner.model, "clean", 0.0)
    with context:
        runner.model.eval()
        for inputs, targets in runner.bundle.test_loader:
            inputs_t = runner._prepare_inputs(inputs)
            if not model_level:
                inputs_t = apply_perturbation(inputs_t, perturbation=perturbation, strength=strength)
            targets_t = runner._prepare_targets(targets)
            metrics, _, _, _, _ = runner._step_batch(inputs=inputs_t, targets=targets_t, train=False, save_dynamics=False)
            collected.append(metrics)
    return _average_metrics(collected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate robustness of a saved MC-DGL-SNN run.")
    parser.add_argument("--run-dir", required=True, help="Run directory under results/.")
    parser.add_argument("--checkpoint", default="best.pt", help="Checkpoint name inside checkpoints/.")
    parser.add_argument("--device", default=None, help="Optional device override, e.g. cpu or cuda.")
    parser.add_argument(
        "--perturbation",
        required=True,
        choices=["clean", "input_noise", "event_dropout", "temporal_jitter", "weight_noise", "quantization"],
        help="Perturbation family.",
    )
    parser.add_argument(
        "--strength",
        action="append",
        default=[],
        help="Perturbation strength. Can be repeated multiple times.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    strengths = [0.0] if not args.strength else [float(item) for item in args.strength]
    runner = _load_runner(run_dir=run_dir, checkpoint_name=args.checkpoint, device_override=args.device)

    rows = []
    for strength in strengths:
        metrics = evaluate_robustness(runner=runner, perturbation=args.perturbation, strength=strength)
        row = {
            "run_dir": str(run_dir),
            "experiment": runner.experiment_cfg["name"],
            "dataset": runner.dataset_cfg["name"],
            "compartment_type": runner.model_cfg.get("compartment_type", "three"),
            "training_mode": runner.training_cfg["mode"],
            "feedback_mode": runner.training_cfg.get("feedback_mode", runner.model_cfg.get("feedback_mode", "fixed")),
            "perturbation": args.perturbation,
            "strength": strength,
            **metrics,
        }
        rows.append(row)

    output_path = run_dir / "artifacts" / f"robustness_{args.perturbation}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
