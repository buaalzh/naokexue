"""CIFAR 图像预处理与批次加载。"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


CIFAR = {
    "cifar10": (datasets.CIFAR10, (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "cifar100": (datasets.CIFAR100, (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
}


def image_transform(dataset, train=False):
    _, mean, std = CIFAR[dataset]
    ops = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] if train else []
    return transforms.Compose([*ops, transforms.ToTensor(), transforms.Normalize(mean, std)])


def make_loader(cfg, data_root, train, workers=0, download=False):
    dataset, _, _ = CIFAR[cfg.dataset]
    root = Path(data_root) / cfg.dataset
    images = dataset(root, train=train, transform=image_transform(cfg.dataset, train),
                     download=download)
    if len(images.classes) != cfg.classes:
        raise ValueError("类别数与数据集不一致")
    return DataLoader(
        images, batch_size=cfg.batch_size, shuffle=train, drop_last=train,
        num_workers=workers, pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(cfg.seed),
    )
