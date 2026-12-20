from __future__ import annotations

import copy
import json

from src.trainers import ExperimentRunner
from src.utils.config import apply_overrides, build_arg_parser, load_yaml_config


def _set_by_path(config: dict, path: str, value) -> None:
    cursor = config
    parts = path.split(".")
    for key in parts[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            cursor[key] = {}
        cursor = cursor[key]
    cursor[parts[-1]] = value


def _expand_ablation_configs(config: dict) -> list[dict]:
    ablation_cfg = config.get("ablation")
    if not ablation_cfg:
        return [config]

    axis = ablation_cfg["axis"]
    named_values = ablation_cfg.get("named_values")
    if named_values:
        items = list(named_values.items())
    else:
        items = [(str(value).replace(".", "_"), value) for value in list(ablation_cfg["values"])]
    expanded = []
    for suffix, value in items:
        local_config = copy.deepcopy(config)
        target_path = axis if "." in axis else f"model.{axis}"
        if axis in {"local_rule_mode"}:
            target_path = f"training.{axis}"
        if axis in {"feedback_mode"}:
            target_path = f"training.{axis}"
        _set_by_path(local_config, target_path, value)
        local_config["experiment"]["name"] = f"{local_config['experiment']['name']}_{suffix}"
        expanded.append(local_config)
    return expanded


def main() -> None:
    parser = build_arg_parser("Train MC-DGL-SNN experiments.")
    args = parser.parse_args()
    config = load_yaml_config(args.config)
    config = apply_overrides(config, args.override)

    summaries = []
    for expanded_config in _expand_ablation_configs(config):
        seeds = list(
            expanded_config.get("experiment", {}).get(
                "seeds",
                [expanded_config["training"].get("seed", 7)],
            )
        )
        for seed in seeds:
            runner = ExperimentRunner(config=json.loads(json.dumps(expanded_config)), seed=int(seed))
            summaries.append(runner.run())

    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
