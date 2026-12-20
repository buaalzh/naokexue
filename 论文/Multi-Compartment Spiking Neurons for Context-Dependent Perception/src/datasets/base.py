from __future__ import annotations

from dataclasses import dataclass

from torch.utils.data import DataLoader, Dataset


@dataclass
class DatasetBundle:
    train_dataset: Dataset
    val_dataset: Dataset
    test_dataset: Dataset
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    info: dict
