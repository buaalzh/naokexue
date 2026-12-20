from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset, random_split

from src.datasets.base import DatasetBundle
from src.datasets.event_stream import build_event_dataset
from src.datasets.static_vision import build_static_dataset


def _resolve_val_split(dataset_cfg: dict, dataset_name: str) -> float:
    if "val_split" in dataset_cfg:
        return float(dataset_cfg["val_split"])
    if dataset_name == "shd":
        return 0.1
    return 0.0


def _split_train_val(
    train_dataset: Dataset,
    test_dataset: Dataset,
    dataset_cfg: dict,
    dataset_name: str,
) -> tuple[Dataset, Dataset, dict]:
    val_split = _resolve_val_split(dataset_cfg, dataset_name)
    split_seed = int(dataset_cfg.get("split_seed", dataset_cfg.get("seed", 7)))
    info = {
        "val_split": val_split,
        "split_seed": split_seed,
        "val_uses_test_dataset": False,
    }

    if val_split <= 0.0:
        info["val_uses_test_dataset"] = True
        return train_dataset, test_dataset, info

    if val_split >= 1.0:
        val_size = int(val_split)
    else:
        val_size = int(round(len(train_dataset) * val_split))
    val_size = max(1, min(val_size, len(train_dataset) - 1))
    train_size = len(train_dataset) - val_size
    generator = torch.Generator().manual_seed(split_seed)
    train_subset, val_subset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=generator,
    )
    return train_subset, val_subset, info


def build_dataloaders(dataset_cfg: dict) -> DatasetBundle:
    name = dataset_cfg["name"].lower()
    if name in {"mnist", "fashionmnist", "cifar10"}:
        train_dataset, info_train = build_static_dataset(dataset_cfg, train=True)
        test_dataset, info_test = build_static_dataset(dataset_cfg, train=False)
    elif name == "shd":
        train_dataset, info_train = build_event_dataset(dataset_cfg, train=True)
        test_dataset, info_test = build_event_dataset(dataset_cfg, train=False)
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    info = dict(info_train)
    info.update({key: value for key, value in info_test.items() if key not in info})
    info["fallback_used"] = bool(info_train.get("fallback_used", False)) or bool(info_test.get("fallback_used", False))
    info["dataset_name"] = name

    train_dataset, val_dataset, split_info = _split_train_val(
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        dataset_cfg=dataset_cfg,
        dataset_name=name,
    )
    info.update(split_info)
    info["train_size"] = len(train_dataset)
    info["val_size"] = len(val_dataset)
    info["test_size"] = len(test_dataset)

    split_seed = int(info["split_seed"])
    train_generator = torch.Generator().manual_seed(split_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(dataset_cfg.get("batch_size", 64)),
        shuffle=True,
        num_workers=int(dataset_cfg.get("num_workers", 0)),
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(dataset_cfg.get("eval_batch_size", dataset_cfg.get("batch_size", 64))),
        shuffle=False,
        num_workers=int(dataset_cfg.get("num_workers", 0)),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(dataset_cfg.get("eval_batch_size", dataset_cfg.get("batch_size", 64))),
        shuffle=False,
        num_workers=int(dataset_cfg.get("num_workers", 0)),
    )
    return DatasetBundle(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        info=info,
    )
