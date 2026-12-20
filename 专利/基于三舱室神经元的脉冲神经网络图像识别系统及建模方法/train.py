import argparse
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from three_compartment import ModelConfig, ThreeCompartmentClassifier
from three_compartment.data import DataConfig, build_data
from three_compartment.experiment import (capture_rng, evaluate, restore_rng, runtime_info,
                                          save_checkpoint, save_json, seed_worker, set_seed, source_digest)


def main():
    parser = argparse.ArgumentParser(description="Train the three-compartment image classifier")
    parser.add_argument("--config", default="configs/cifar10.json")
    parser.add_argument("--data-root")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", help="Resume from last.pt at an epoch boundary")
    parser.add_argument("--stop-after", type=int, help="Stop after this epoch without changing the schedule")
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.data_root:
        settings["data"]["root"] = args.data_root
    cfg, data_cfg, training = ModelConfig(**settings["model"]), DataConfig(**settings["data"]), settings["training"]
    settings["model"] = cfg.to_dict()
    settings["data"] = data_cfg.to_dict()
    if cfg.in_channels != data_cfg.channels:
        raise ValueError("Model and data channels differ")
    if args.workers < 0 or training["epochs"] < 1 or training["batch_size"] < 2:
        raise ValueError("Invalid training sizes")
    if args.stop_after is not None and not 1 <= args.stop_after <= training["epochs"]:
        raise ValueError("stop-after must lie within the configured schedule")
    output = Path(args.output).resolve()
    if output == Path(data_cfg.root).resolve() or Path(data_cfg.root).resolve() in output.parents:
        raise ValueError("Training outputs must be outside the dataset directory")
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("Output directory is not empty; choose a new directory or resume")
    output.mkdir(parents=True, exist_ok=True)
    set_seed(training["seed"])
    device = torch.device(args.device)
    train_set, train_meta = build_data(data_cfg, "train")
    val_set, val_meta = build_data(data_cfg, "val")
    if len(train_meta["class_to_idx"]) != cfg.num_classes:
        raise ValueError("Configured class count differs from data")
    if len(train_set) < 2:
        raise ValueError("Training requires at least two samples")
    generator = torch.Generator().manual_seed(training["seed"])
    # Recreate workers each epoch so their seed is captured by the loader generator.
    train_loader = DataLoader(train_set, batch_size=training["batch_size"], shuffle=True,
                              num_workers=args.workers, worker_init_fn=seed_worker, generator=generator,
                              pin_memory=device.type == "cuda", drop_last=len(train_set) % training["batch_size"] == 1)
    val_loader = DataLoader(val_set, batch_size=training["batch_size"], num_workers=args.workers,
                            generator=torch.Generator().manual_seed(0), pin_memory=device.type == "cuda")
    model = ThreeCompartmentClassifier(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training["epochs"])
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=training.get("label_smoothing", 0.05))
    history, start_epoch, best = [], 0, -1.0
    digest = source_digest()
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint["settings"] != settings or checkpoint["source_sha256"] != digest:
            raise ValueError("Resume requires the same source and full experiment settings")
        if checkpoint["train_metadata"] != train_meta or checkpoint["validation_metadata"] != val_meta:
            raise ValueError("Dataset contents or split changed since the checkpoint")
        if checkpoint["runtime"]["device"] != str(device) or checkpoint["workers"] != args.workers:
            raise ValueError("Exact resume requires the same device and worker count")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        history, start_epoch, best = checkpoint["history"], checkpoint["epoch"], checkpoint["best_validation"]
        restore_rng(checkpoint["rng"], generator)
        if Path(args.resume).resolve().parent != output:
            raise ValueError("Resume into the original run directory to preserve best.pt")
    save_json(output / "config.json", settings)
    runtime = runtime_info(device)
    save_json(output / "environment.json", runtime)
    final_epoch = args.stop_after or training["epochs"]
    for epoch in range(start_epoch, final_epoch):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        start = time.perf_counter()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            scores, _ = model(images)
            loss = criterion(scores, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), training.get("grad_clip", 1.0), error_if_nonfinite=True)
            optimizer.step()
            batch = len(labels)
            loss_sum += loss.item() * batch
            correct += (scores.argmax(1) == labels).sum().item()
            total += batch
        scheduler.step()
        validation = evaluate(model, val_loader, device)
        improved = validation["accuracy_percent"] > best
        best = max(best, validation["accuracy_percent"])
        row = {"epoch": epoch + 1, "train_samples": total, "train_loss": loss_sum / total,
               "train_accuracy_percent": 100 * correct / total, "validation": validation,
               "seconds": time.perf_counter() - start, "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        payload = {"format_version": 1, "epoch": epoch + 1, "model": model.state_dict(),
                   "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                   "settings": settings, "train_metadata": train_meta, "validation_metadata": val_meta,
                   "best_validation": best, "history": history, "rng": capture_rng(generator),
                   "runtime": runtime, "workers": args.workers, "source_sha256": digest}
        save_checkpoint(output / "last.pt", payload)
        if improved:
            save_checkpoint(output / "best.pt", payload)
        save_json(output / "history.json", history)
        print(f"Epoch {epoch + 1}/{training['epochs']} loss={row['train_loss']:.4f} "
              f"train={row['train_accuracy_percent']:.2f}% val={validation['accuracy_percent']:.2f}% "
              f"eta={validation['spike_weight']:.4f} seconds={row['seconds']:.1f}", flush=True)


if __name__ == "__main__":
    main()
