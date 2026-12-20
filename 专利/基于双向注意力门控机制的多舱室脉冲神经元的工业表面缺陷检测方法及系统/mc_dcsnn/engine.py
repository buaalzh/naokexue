import torch
from spikingjelly.activation_based import neuron
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .model import MultiCompartmentNode


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        counts = model(images).sum(dim=0)
        loss = torch.nn.functional.cross_entropy(counts, targets)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * targets.numel()
        correct += (counts.argmax(1) == targets).sum().item()
        total += targets.numel()
    if not total:
        raise ValueError("Training loader is empty")
    return {"loss": total_loss / total, "accuracy": correct / total}


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    all_targets, all_predictions = [], []
    spikes = 0.0
    neuron_steps = 0

    def monitor(module, inputs, output):
        nonlocal spikes, neuron_steps
        # The encoder's one cached spike map is logically reused T times.
        multiplier = model.config.time_steps if module is model.encoder.lif else 1
        spikes += output.sum().item() * multiplier
        neuron_steps += output.numel() * multiplier

    hooks = [module.register_forward_hook(monitor) for module in model.modules()
             if isinstance(module, (neuron.LIFNode, MultiCompartmentNode))]
    total_loss = 0.0
    try:
        for images, targets in loader:
            counts = model(images.to(device)).sum(0)
            total_loss += torch.nn.functional.cross_entropy(counts, targets.to(device), reduction="sum").item()
            all_targets.extend(targets.tolist())
            all_predictions.extend(counts.argmax(1).cpu().tolist())
    finally:
        for hook in hooks:
            hook.remove()
        model.reset()
    if not all_targets:
        raise ValueError("Evaluation loader is empty")
    labels = list(range(model.config.num_classes))
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_predictions, labels=labels, average="macro", zero_division=0,
    )
    return {
        "samples": len(all_targets), "loss": total_loss / len(all_targets),
        "accuracy": float(accuracy_score(all_targets, all_predictions)),
        "macro_precision": float(precision), "macro_recall": float(recall), "macro_f1": float(f1),
        "spike_rate": spikes / neuron_steps if neuron_steps else 0.0,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "confusion_matrix": confusion_matrix(all_targets, all_predictions, labels=labels).tolist(),
    }
