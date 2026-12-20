import torch
from torch.utils.data import DataLoader, TensorDataset

from three_compartment import ModelConfig, ThreeCompartmentClassifier
from three_compartment.experiment import capture_rng, evaluate, restore_rng, save_checkpoint, set_seed


def test_safe_checkpoint_metrics_rng_and_full_evaluation(tmp_path):
    torch.set_num_threads(2)
    set_seed(42)
    generator = torch.Generator().manual_seed(42)
    model = ThreeCompartmentClassifier(ModelConfig(num_classes=2, feature_dim=8, hidden_dim=16))
    images, targets = torch.rand(5, 3, 16, 16), torch.tensor([0, 1, 0, 1, 0])
    report = evaluate(model, DataLoader(TensorDataset(images, targets), batch_size=3), torch.device("cpu"))
    assert report["samples"] == 5
    assert sum(map(sum, report["confusion_matrix"])) == 5
    payload = {"metrics": report, "rng": capture_rng(generator), "model": model.state_dict()}
    save_checkpoint(tmp_path / "last.pt", payload)
    expected = torch.rand(4)
    loaded = torch.load(tmp_path / "last.pt", weights_only=True)
    restore_rng(loaded["rng"], generator)
    torch.testing.assert_close(torch.rand(4), expected, rtol=0, atol=0)
    assert loaded["metrics"] == report
