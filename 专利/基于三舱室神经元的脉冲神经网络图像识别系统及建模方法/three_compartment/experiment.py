import hashlib
import json
import os
from pathlib import Path
import random
import platform
import sys
import time

import numpy as np
import torch
import torchvision
import PIL


def set_seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def capture_rng(generator):
    np_state = np.random.get_state()
    return {"python": random.getstate(), "numpy": (np_state[0], np_state[1].tolist(), *np_state[2:]),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": generator.get_state()}


def restore_rng(state, generator):
    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state((np_state[0], np.array(np_state[1], dtype=np.uint32), *np_state[2:]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    generator.set_state(state["loader"].cpu())


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def source_digest():
    root = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for p in sorted(root.glob("*.py")) + sorted((root / "three_compartment").glob("*.py")):
        digest.update(p.relative_to(root).as_posix().encode())
        digest.update(p.read_bytes())
    return digest.hexdigest()


def runtime_info(device):
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda,
            "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "python": sys.version, "platform": platform.platform(), "torchvision": str(torchvision.__version__),
            "numpy": str(np.__version__), "pillow": str(PIL.__version__)}


@torch.inference_mode()
def evaluate(model, loader, device):
    previous_training = model.training
    model.eval()
    classes = model.config.num_classes
    confusion = torch.zeros(classes, classes, dtype=torch.long, device=device)
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    count = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        scores, aux = model(images)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite classification scores")
        prediction = scores.argmax(1)
        confusion += torch.bincount(labels * classes + prediction, minlength=classes ** 2).view(classes, classes)
        batch = len(labels)
        loss = torch.nn.functional.cross_entropy(scores, labels, reduction="sum")
        totals += torch.stack((loss, aux["hidden_rate"].mean() * batch,
                               aux["fast_rate"].mean() * batch, aux["output_rate"].mean() * batch)).double()
        count += batch
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    if not count:
        raise ValueError("Empty evaluation set")
    matrix = confusion.cpu().numpy()
    tp = matrix.diagonal().astype(float)
    precision = tp / np.maximum(matrix.sum(0), 1)
    recall = tp / np.maximum(matrix.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    average = (totals / count).cpu().tolist()
    model.train(previous_training)
    return {"samples": count, "accuracy_percent": float(100 * tp.sum() / count),
            "macro_f1": float(f1.mean()), "balanced_accuracy": float(recall.mean()),
            "loss": average[0], "hidden_spike_rate": average[1], "fast_spike_rate": average[2],
            "output_spike_rate": average[3], "seconds": seconds, "images_per_second": count / seconds,
            "spike_weight": float(model.readout.spike_weight.detach().cpu()), "confusion_matrix": matrix.tolist()}
