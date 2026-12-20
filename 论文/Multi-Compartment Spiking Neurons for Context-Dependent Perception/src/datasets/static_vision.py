from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms


def encode_static_sequence(
    image: torch.Tensor,
    time_steps: int,
    encoding: str = "poisson",
) -> torch.Tensor:
    image = image.clamp(0.0, 1.0)
    if encoding == "repeat":
        return image.unsqueeze(0).repeat(time_steps, *([1] * image.ndim))
    if encoding == "latency":
        flattened = image.flatten()
        spike_times = ((1.0 - flattened) * max(time_steps - 1, 1)).round().long()
        seq = torch.zeros(time_steps, flattened.numel(), dtype=image.dtype)
        seq[spike_times, torch.arange(flattened.numel())] = (flattened > 0).to(image.dtype)
        return seq.reshape(time_steps, *image.shape)
    if encoding != "poisson":
        raise ValueError(f"Unsupported encoding: {encoding}")
    repeated = image.unsqueeze(0).repeat(time_steps, *([1] * image.ndim))
    return torch.bernoulli(repeated)


class StaticVisionSequenceDataset(Dataset):
    def __init__(
        self,
        base_dataset: Dataset,
        time_steps: int,
        encoding: str = "poisson",
        flatten: bool = False,
    ) -> None:
        self.base_dataset = base_dataset
        self.time_steps = time_steps
        self.encoding = encoding
        self.flatten = flatten

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, target = self.base_dataset[index]
        if not torch.is_tensor(image):
            image = transforms.ToTensor()(image)
        sequence = encode_static_sequence(image, self.time_steps, self.encoding)
        if self.flatten:
            sequence = sequence.flatten(start_dim=1)
        return sequence, int(target)


def _base_transform() -> Callable:
    return transforms.Compose([transforms.ToTensor()])


def build_static_dataset(dataset_cfg: dict, train: bool) -> tuple[Dataset, dict]:
    name = dataset_cfg["name"].lower()
    root = Path(dataset_cfg["root"])
    root.mkdir(parents=True, exist_ok=True)
    time_steps = int(dataset_cfg["time_steps"])
    encoding = dataset_cfg.get("encoding", "poisson")
    flatten = bool(dataset_cfg.get("flatten", False))
    fallback_to_fake = bool(dataset_cfg.get("fallback_to_fake", True))

    info: dict = {"fallback_used": False}
    dataset = None

    def build_real(download: bool):
        if name == "mnist":
            return datasets.MNIST(root=root, train=train, transform=_base_transform(), download=download), {
                "num_classes": 10,
                "input_shape": [1, 28, 28],
            }
        if name == "fashionmnist":
            return datasets.FashionMNIST(root=root, train=train, transform=_base_transform(), download=download), {
                "num_classes": 10,
                "input_shape": [1, 28, 28],
            }
        if name == "cifar10":
            return datasets.CIFAR10(root=root, train=train, transform=_base_transform(), download=download), {
                "num_classes": 10,
                "input_shape": [3, 32, 32],
            }
        raise ValueError(f"Unsupported static dataset: {name}")

    for download in (False, True):
        if dataset is not None:
            break
        try:
            base, real_info = build_real(download=download)
            info.update(real_info)
            dataset = StaticVisionSequenceDataset(base, time_steps=time_steps, encoding=encoding, flatten=flatten)
        except Exception:
            dataset = None

    if dataset is None:
        if not fallback_to_fake:
            raise RuntimeError(f"Failed to load dataset: {name}")
        size_key = "fake_train_size" if train else "fake_test_size"
        size = int(dataset_cfg.get(size_key, 1024))
        image_size = (1, 28, 28) if name in {"mnist", "fashionmnist"} else (3, 32, 32)
        base = datasets.FakeData(
            size=size,
            image_size=image_size,
            num_classes=10,
            transform=transforms.ToTensor(),
        )
        info.update(
            {
                "num_classes": 10,
                "input_shape": list(image_size),
                "fallback_used": True,
            }
        )
        dataset = StaticVisionSequenceDataset(base, time_steps=time_steps, encoding=encoding, flatten=flatten)

    info["time_steps"] = time_steps
    info["flatten"] = flatten
    if flatten:
        info["input_dim"] = int(torch.tensor(info["input_shape"]).prod().item())
    return dataset, info
