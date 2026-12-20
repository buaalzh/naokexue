import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from mc_dcsnn import MCDCSNN, ModelConfig
from mc_dcsnn.data import SurfaceDataset, discover_samples, image_transform, make_split
from mc_dcsnn.engine import evaluate, train_epoch
from mc_dcsnn.runtime import choose_device, load_checkpoint, save_checkpoint, seed_worker, set_seed, write_json


def main():
    parser = argparse.ArgumentParser(description="Train the multi-compartment spiking defect classifier")
    parser.add_argument("--dataset", choices=("neu-cls", "xsdd"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config_path = args.config or Path(__file__).parent / "configs" / f"{args.dataset}.json"
    settings = json.loads(config_path.read_text(encoding="utf-8"))
    for name in ("epochs", "batch_size", "image_size", "seed"):
        if getattr(args, name) is not None:
            settings[name] = getattr(args, name)
    for name in ("epochs", "batch_size"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if args.workers < 0:
        raise ValueError("workers must be nonnegative")
    if not 0 < settings["learning_rate"] < float("inf"):
        raise ValueError("learning_rate must be finite and positive")
    train_transform = image_transform(settings["image_size"], training=True)
    eval_transform = image_transform(settings["image_size"], training=False)
    set_seed(settings["seed"])
    device = choose_device(args.device)
    classes, samples = discover_samples(args.data_root, args.dataset)
    split = make_split(samples, classes, settings["seed"], settings["val_fraction"], settings["test_fraction"])
    model = MCDCSNN(ModelConfig(num_classes=len(classes), **settings["model"])).to(device)
    datasets = {
        name: SurfaceDataset(args.data_root, samples, split[name], train_transform if name == "train" else eval_transform)
        for name in ("train", "val", "test")
    }
    sampler = None
    if args.dataset == "xsdd":
        labels = [samples[index][1] for index in split["train"]]
        counts = np.bincount(labels, minlength=len(classes))
        weights = [1.0 / int(counts[label]) for label in labels]
        sampler = WeightedRandomSampler(
            weights, len(weights), replacement=True,
            generator=torch.Generator().manual_seed(settings["seed"] + 3),
        )
    loaders = {
        name: DataLoader(
            dataset, batch_size=settings["batch_size"],
            shuffle=(name == "train" and sampler is None),
            sampler=sampler if name == "train" else None,
            num_workers=args.workers, worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(settings["seed"] + offset),
            pin_memory=device.type == "cuda",
        ) for offset, (name, dataset) in enumerate(datasets.items())
    }
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use an empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", {**settings, "dataset": args.dataset, "classes": classes})
    write_json(output / "split.json", split)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])
    best_accuracy = -1.0
    fields = ("epoch", "learning_rate", "train_loss", "train_accuracy", "validation_loss", "validation_accuracy")
    with (output / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, settings["epochs"] + 1):
            training = train_epoch(model, loaders["train"], optimizer, device)
            validation = evaluate(model, loaders["val"], device)
            writer.writerow({
                "epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": training["loss"], "train_accuracy": training["accuracy"],
                "validation_loss": validation["loss"], "validation_accuracy": validation["accuracy"],
            })
            stream.flush()
            if validation["accuracy"] > best_accuracy:
                best_accuracy = validation["accuracy"]
                save_checkpoint(output / "best.pt", model, classes, split, settings["image_size"], epoch, best_accuracy)
            print(f"Epoch {epoch:03d}/{settings['epochs']} | loss {training['loss']:.4f} | "
                  f"train {training['accuracy']:.2%} | validation {validation['accuracy']:.2%}", flush=True)
            scheduler.step()
    save_checkpoint(output / "last.pt", model, classes, split, settings["image_size"], epoch, validation["accuracy"])
    best_model, checkpoint = load_checkpoint(output / "best.pt", device)
    metrics = evaluate(best_model, loaders["test"], device)
    metrics.update({"split": "test", "classes": classes, "best_epoch": checkpoint["epoch"],
                    "best_validation_accuracy": best_accuracy})
    write_json(output / "test_metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
