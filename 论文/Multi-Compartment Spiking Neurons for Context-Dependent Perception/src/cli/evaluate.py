from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.trainers import ExperimentRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved MC-DGL-SNN run.")
    parser.add_argument("--run-dir", required=True, help="Run directory under results/.")
    parser.add_argument("--checkpoint", default="best.pt", help="Checkpoint name inside checkpoints/.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config snapshot: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    seed = int(run_dir.name.split("_seed")[1].split("_")[0]) if "_seed" in run_dir.name else int(config["training"].get("seed", 7))
    runner = ExperimentRunner(config=config, seed=seed)
    checkpoint_path = run_dir / "checkpoints" / args.checkpoint
    payload = torch.load(checkpoint_path, map_location=runner.device)
    runner.model.load_state_dict(payload["model_state"])
    metrics, _ = runner._run_epoch(epoch=0, split=args.split)
    summary = {
        "run_dir": str(run_dir),
        "checkpoint": args.checkpoint,
        "split": args.split,
        "checkpoint_selection_split": payload.get("best_selection_split", "unknown"),
        "checkpoint_note": "best.pt is expected to be selected by validation accuracy in clean-val runs.",
        **{key: value for key, value in metrics.items() if key != "confusion_matrix_sum"},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
