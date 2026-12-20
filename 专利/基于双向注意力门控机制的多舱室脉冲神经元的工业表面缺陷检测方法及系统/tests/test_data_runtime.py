import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from mc_dcsnn import MCDCSNN, ModelConfig
from mc_dcsnn.data import SurfaceDataset, discover_samples, image_transform, make_split, validate_split
from mc_dcsnn.engine import evaluate
from mc_dcsnn.runtime import load_checkpoint, save_checkpoint


class DataRuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make_folder_images(self):
        generator = np.random.default_rng(42)
        for label in ("crack", "spot", "scratch"):
            directory = self.root / "images" / label
            directory.mkdir(parents=True)
            for index in range(10):
                image = Image.fromarray(generator.integers(0, 256, (16, 16), dtype=np.uint8))
                image.save(directory / f"{index}.png")
        return self.root / "images"

    def test_neu_flat_names_and_case(self):
        for filename in ("Cr_1.bmp", "Cr_2.PNG", "pitted-surface_1.jpg", "pitted-surface_2.tif"):
            Image.new("L", (8, 8)).save(self.root / filename)
        classes, samples = discover_samples(self.root, "neu-cls")
        self.assertEqual(classes, ["cr", "pitted-surface"])
        self.assertEqual(len(samples), 4)
        Image.new("L", (8, 8)).save(self.root / "unknown.png")
        with self.assertRaises(ValueError):
            discover_samples(self.root, "neu-cls")

    def test_split_is_stratified_disjoint_and_reproducible(self):
        root = self.make_folder_images()
        classes, samples = discover_samples(root, "xsdd")
        first = make_split(samples, classes)
        self.assertEqual(first, make_split(samples, classes))
        validate_split(first, classes, samples)
        self.assertEqual([len(first[k]) for k in ("train", "val", "test")], [18, 6, 6])
        for name in ("train", "val", "test"):
            self.assertEqual({samples[i][1] for i in first[name]}, {0, 1, 2})
        corrupted = copy.deepcopy(first)
        corrupted["test"][0] = corrupted["train"][0]
        with self.assertRaises(ValueError):
            validate_split(corrupted, classes, samples)
        with self.assertRaises(ValueError):
            validate_split(first, list(reversed(classes)), samples)

    def test_evaluation_transform_is_deterministic(self):
        root = self.make_folder_images()
        classes, samples = discover_samples(root, "xsdd")
        dataset = SurfaceDataset(root, samples, range(len(samples)), image_transform(12))
        first, label = dataset[0]
        second, _ = dataset[0]
        self.assertEqual(first.shape, (1, 12, 12))
        torch.testing.assert_close(first, second)
        self.assertGreaterEqual(first.min().item(), -1)
        self.assertLessEqual(first.max().item(), 1)

    def test_checkpoint_roundtrip_preserves_predictions_and_classes(self):
        root = self.make_folder_images()
        classes, samples = discover_samples(root, "xsdd")
        split = make_split(samples, classes)
        model = MCDCSNN(ModelConfig(3, initial_channels=4, growth_rate=4, dense_blocks=2)).eval()
        image = torch.randn(2, 1, 16, 16)
        with torch.no_grad():
            expected = model(image)
        path = self.root / "model.pt"
        save_checkpoint(path, model, classes, split, 16, 1, 0.5)
        restored, checkpoint = load_checkpoint(path, torch.device("cpu"))
        with torch.no_grad():
            actual = restored(image)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(checkpoint["classes"], classes)
        self.assertEqual(checkpoint["split"], split)
        dataset = SurfaceDataset(root, samples, split["test"], image_transform(16))
        result = evaluate(restored, DataLoader(dataset, batch_size=4), torch.device("cpu"))
        self.assertEqual(result["samples"], 6)
        self.assertEqual(sum(map(sum, result["confusion_matrix"])), 6)
        self.assertTrue(0 <= result["spike_rate"] <= 1)

    def test_invalid_splits_are_rejected(self):
        with self.assertRaises(ValueError):
            make_split([["a", 0], ["b", 1]], ["a", "b"])
        with self.assertRaises(ValueError):
            make_split([["a", 0], ["b", 1]], ["a", "b"], val_fraction=0.8, test_fraction=0.4)


if __name__ == "__main__":
    unittest.main()
