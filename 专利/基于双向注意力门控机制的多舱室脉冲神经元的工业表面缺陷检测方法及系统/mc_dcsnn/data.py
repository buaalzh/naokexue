from collections import Counter
from pathlib import Path
import re

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_SUFFIXES = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def discover_samples(root, layout):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    samples = []
    if layout == "neu-cls":
        for path in sorted(root.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                match = re.fullmatch(r"([A-Za-z]+(?:-[A-Za-z]+)*)[_-]?\d+", path.stem)
                if match is None:
                    raise ValueError(f"NEU-CLS filenames must contain a class prefix and image number: {path.name}")
                samples.append((path.relative_to(root).as_posix(), match.group(1).lower()))
    elif layout == "xsdd":
        for directory in sorted(root.iterdir()):
            if directory.is_dir() and not directory.name.startswith("."):
                images = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
                if not images:
                    raise ValueError(f"Class directory contains no images: {directory.name}")
                samples.extend((p.relative_to(root).as_posix(), directory.name) for p in images)
    else:
        raise ValueError(f"Unsupported dataset layout: {layout}")
    classes = sorted({label for _, label in samples})
    if len(classes) < 2:
        raise ValueError("Dataset must contain images from at least two classes")
    class_to_idx = {name: index for index, name in enumerate(classes)}
    return classes, [[path, class_to_idx[label]] for path, label in samples]


def make_split(samples, classes, seed=42, val_fraction=0.2, test_fraction=0.2):
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1 or val_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must be positive and sum to less than one")
    targets = np.asarray([label for _, label in samples])
    if min(Counter(targets).values()) < 3:
        raise ValueError("Each class needs at least three images for train/validation/test splitting")
    indices = np.arange(len(samples))
    try:
        train_val, test = train_test_split(indices, test_size=test_fraction, stratify=targets, random_state=seed)
        train, val = train_test_split(
            train_val, test_size=val_fraction / (1 - test_fraction),
            stratify=targets[train_val], random_state=seed,
        )
    except ValueError as error:
        raise ValueError(f"Not enough samples for the requested stratified split: {error}") from error
    result = {"classes": list(classes), "samples": samples, "seed": seed}
    for name, subset in (("train", train), ("val", val), ("test", test)):
        if set(targets[subset]) != set(range(len(classes))):
            raise ValueError(f"The {name} split is missing classes; use more images or larger split fractions")
        result[name] = sorted(int(i) for i in subset)
    return result


def validate_split(manifest, classes, samples):
    if manifest["classes"] != classes or manifest["samples"] != samples:
        raise ValueError("Dataset paths or class labels differ from the saved split")
    subsets = [manifest[name] for name in ("train", "val", "test")]
    flat = [index for subset in subsets for index in subset]
    if any(not subset for subset in subsets) or sorted(flat) != list(range(len(samples))):
        raise ValueError("Saved splits must be disjoint and cover every image exactly once")
    expected_classes = set(range(len(classes)))
    if any({samples[index][1] for index in subset} != expected_classes for subset in subsets):
        raise ValueError("Every saved split must contain all classes")


def image_transform(image_size=64, training=False):
    if type(image_size) is not int or image_size < 4:
        raise ValueError("image_size must be an integer >= 4")
    operations = [transforms.Resize((image_size, image_size))]
    if training:
        operations.extend([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()])
    operations.extend([transforms.Grayscale(1), transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    return transforms.Compose(operations)


class SurfaceDataset(Dataset):
    def __init__(self, root, samples, indices, transform):
        self.root = Path(root).resolve()
        self.samples = samples
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        relative_path, label = self.samples[self.indices[index]]
        path = (self.root / relative_path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Image path escapes the dataset directory")
        with Image.open(path) as source:
            image = source.convert("L")
        return self.transform(image), label
