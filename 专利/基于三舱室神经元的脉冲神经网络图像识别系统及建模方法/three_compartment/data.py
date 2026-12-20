from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path

import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class DataConfig:
    dataset: str = "cifar10"
    root: str = "./data"
    image_size: int = 32
    channels: int = 3
    validation_fraction: float = 0.1
    split_seed: int = 42
    download: bool = False

    def __post_init__(self):
        if self.dataset not in ("cifar10", "imagefolder"):
            raise ValueError("dataset must be cifar10 or imagefolder")
        if self.channels not in (1, 3) or self.image_size < 8:
            raise ValueError("Invalid image shape")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between zero and one")

    def to_dict(self):
        return asdict(self)


def image_transform(config, training):
    operations = []
    if config.channels == 1:
        operations.append(transforms.Grayscale(1))
    if config.dataset == "imagefolder":
        operations.append(transforms.Resize((config.image_size, config.image_size)))
    elif config.image_size != 32:
        operations.append(transforms.Resize((config.image_size, config.image_size)))
    if training and config.dataset == "cifar10":
        operations.extend((transforms.RandomCrop(config.image_size, padding=4),
                           transforms.RandomHorizontalFlip()))
    operations.append(transforms.ToTensor())
    if config.dataset == "cifar10" and config.channels == 3:
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    else:
        mean, std = (0.5,) * config.channels, (0.5,) * config.channels
    operations.append(transforms.Normalize(mean, std))
    return transforms.Compose(operations)


def _file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(entries):
    return hashlib.sha256("\n".join(f"{name}:{value}" for name, value in sorted(entries)).encode()).hexdigest()


def stratified_split(targets, fraction, seed):
    targets = torch.as_tensor(targets)
    generator = torch.Generator().manual_seed(seed)
    train, validation = [], []
    for label in targets.unique(sorted=True):
        indices = (targets == label).nonzero().flatten()
        if len(indices) < 2:
            raise ValueError("Each class needs at least two training examples")
        indices = indices[torch.randperm(len(indices), generator=generator)].tolist()
        count = min(len(indices) - 1, max(1, round(len(indices) * fraction)))
        validation.extend(indices[:count])
        train.extend(indices[count:])
    return sorted(train), sorted(validation)


def build_data(config: DataConfig, split):
    if split not in ("train", "val", "test"):
        raise ValueError("Unknown split")
    root = Path(config.root).expanduser().resolve()
    metadata = {"dataset": config.dataset, "image_size": config.image_size, "channels": config.channels}
    if config.dataset == "cifar10":
        base = datasets.CIFAR10(str(root), train=split != "test", download=config.download,
                                transform=image_transform(config, split == "train"))
        if split != "test":
            training, validation = stratified_split(base.targets, config.validation_fraction, config.split_seed)
            dataset = Subset(base, training if split == "train" else validation)
            metadata["split_hash"] = _fingerprint([("train", str(training)), ("val", str(validation))])
        else:
            dataset = base
        files = sorted((root / base.base_folder).glob("*"))
        metadata["fingerprint"] = _fingerprint([(p.name, _file_digest(p)) for p in files if p.is_file()])
        metadata["class_to_idx"] = base.class_to_idx
    else:
        # Require explicit industrial train/val/test splits; never select using test labels.
        all_sets = {}
        entries, seen = [], {}
        class_mapping = None
        for name in ("train", "val", "test"):
            ds = datasets.ImageFolder(str(root / name), transform=image_transform(config, name == "train"))
            if class_mapping is not None and ds.class_to_idx != class_mapping:
                raise ValueError(f"Class mappings differ in {name}")
            class_mapping = ds.class_to_idx
            for path, _ in ds.samples:
                digest = _file_digest(path)
                if digest in seen and seen[digest] != name:
                    raise ValueError(f"Identical image content occurs in both {seen[digest]} and {name}")
                seen[digest] = name
                entries.append((str(Path(path).relative_to(root)), digest))
            all_sets[name] = ds
        dataset = all_sets[split]
        metadata["class_to_idx"] = class_mapping
        metadata["fingerprint"] = _fingerprint(entries)
    metadata["size"] = len(dataset)
    if len(metadata["class_to_idx"]) < 2:
        raise ValueError("At least two image classes are required")
    return dataset, metadata
