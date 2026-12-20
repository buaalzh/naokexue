import numpy as np
from PIL import Image
import pytest

from three_compartment.data import DataConfig, build_data, stratified_split


def test_stratified_split_disjoint_complete_reproducible():
    labels = [0] * 10 + [1] * 10
    train, val = stratified_split(labels, 0.2, 42)
    assert len(train) == 16 and len(val) == 4
    assert not set(train) & set(val)
    assert sorted(train + val) == list(range(20))
    assert (train, val) == stratified_split(labels, 0.2, 42)
    assert sum(labels[i] == 0 for i in val) == 2


def make_dataset(root):
    generator = np.random.default_rng(42)
    for split in ("train", "val", "test"):
        for label in ("normal", "defect"):
            directory = root / split / label
            directory.mkdir(parents=True)
            for i in range(2):
                Image.fromarray(generator.integers(0, 256, (20, 20), dtype=np.uint8)).save(directory / f"{i}.png")


def test_gray_imagefolder_and_content_leakage_rejection(tmp_path):
    make_dataset(tmp_path)
    cfg = DataConfig(dataset="imagefolder", root=str(tmp_path), channels=1, image_size=16)
    dataset, metadata = build_data(cfg, "train")
    assert dataset[0][0].shape == (1, 16, 16)
    assert metadata["class_to_idx"] == {"defect": 0, "normal": 1}
    source = tmp_path / "train" / "normal" / "0.png"
    (tmp_path / "test" / "normal" / "0.png").write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="Identical image content"):
        build_data(cfg, "test")
