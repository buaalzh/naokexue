from __future__ import annotations

from datetime import datetime
from pathlib import Path


def create_run_dir(experiment_name: str, seed: int, root: str | Path = "results") -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(root) / f"{experiment_name}_seed{seed}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "figures").mkdir(exist_ok=True)
    (run_dir / "artifacts").mkdir(exist_ok=True)
    return run_dir
