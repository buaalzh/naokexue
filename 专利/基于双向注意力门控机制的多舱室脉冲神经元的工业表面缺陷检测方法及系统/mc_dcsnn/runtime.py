import json
from pathlib import Path
import random

import numpy as np
import torch

from .config import ModelConfig
from .model import MCDCSNN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def choose_device(name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_checkpoint(path, model, classes, split, image_size, epoch, validation_accuracy):
    torch.save({
        "format_version": 1, "model_config": model.config.to_dict(),
        "model_state": model.state_dict(), "classes": classes, "split": split,
        "image_size": image_size, "epoch": epoch, "validation_accuracy": validation_accuracy,
    }, path)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    config = ModelConfig(**checkpoint["model_config"])
    classes = checkpoint["classes"]
    if len(classes) != config.num_classes or len(set(classes)) != len(classes):
        raise ValueError("Checkpoint classes do not match the model configuration")
    model = MCDCSNN(config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model, checkpoint
