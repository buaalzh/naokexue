import argparse
from datetime import datetime
import json
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from multicomp_cifar10.configs import CIFAR10MultiCompartmentConfig
from multicomp_cifar10.models import CIFAR10MultiCompartmentHost
from multicomp_cifar10.utils import set_seed

# Real experiment settings should be read from the CLI and the checkpoint config.
# The dataclass defaults only describe source defaults, not a specific run configuration.


def load_json_if_exists(path):
    # Load JSON if present; fall back safely on missing or malformed files.
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Warning: failed to read JSON from {path}: {exc}")
        return None


def save_json_atomic(path, obj):
    # Write JSON through a temp file, then atomically replace the destination.
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def build_loaders(cfg):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.CIFAR10(root=cfg.data_root, train=True, download=True, transform=train_tf)
    test_ds = datasets.CIFAR10(root=cfg.data_root, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=(cfg.num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=(cfg.num_workers > 0),
    )
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model, loader, device):
    prev_training = model.training
    model.eval()
    if hasattr(loader, "batch_size") and loader.batch_size is not None:
        model.reset_state(loader.batch_size)
    correct = 0
    total = 0
    rate_list = []
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits, aux = model(images)
        pred = logits.argmax(dim=1)
        correct += pred.eq(targets).sum().item()
        total += targets.size(0)
        if isinstance(aux, dict) and "hidden_rate" in aux:
            rate_list.append(aux["hidden_rate"].mean().item())
    acc = 100.0 * correct / max(total, 1)
    mean_rate = sum(rate_list) / max(len(rate_list), 1)
    if prev_training:
        model.train()
    return acc, mean_rate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--save_dir", type=str, default="./runs/cifar10_mc_seed0")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--T", type=int, default=6)
    parser.add_argument("--feature_dim", type=int, default=256)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--encoder_rate_scale", type=float, default=1.15)
    parser.add_argument("--fast_bias", type=float, default=1.5)
    parser.add_argument("--slow_bias", type=float, default=1.0)
    parser.add_argument("--slow_alpha", type=float, default=0.15)
    parser.add_argument("--tau_out", type=float, default=12.0)
    parser.add_argument("--out_v_th", type=float, default=0.25)
    parser.add_argument("--hybrid_spike_weight", type=float, default=0.10)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    cfg = CIFAR10MultiCompartmentConfig()
    cfg.data_root = args.data_root
    cfg.save_dir = args.save_dir
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.T = args.T
    cfg.feature_dim = args.feature_dim
    cfg.hidden_dim = args.hidden_dim
    cfg.lr = args.lr
    cfg.weight_decay = args.weight_decay
    cfg.num_workers = args.num_workers
    cfg.seed = args.seed
    cfg.dropout = args.dropout
    cfg.label_smoothing = args.label_smoothing
    cfg.encoder_rate_scale = args.encoder_rate_scale
    cfg.fast_bias = args.fast_bias
    cfg.slow_bias = args.slow_bias
    cfg.slow_alpha = args.slow_alpha
    cfg.tau_out = args.tau_out
    cfg.out_v_th = args.out_v_th
    cfg.hybrid_spike_weight = args.hybrid_spike_weight
    if args.device is not None:
        cfg.device = args.device

    os.makedirs(cfg.save_dir, exist_ok=True)
    cfg_path = os.path.join(cfg.save_dir, "config.json")
    history_path = os.path.join(cfg.save_dir, "history.json")
    resume_meta_path = os.path.join(cfg.save_dir, "resume_meta.json")
    set_seed(cfg.seed)

    train_loader, test_loader = build_loaders(cfg)

    model = CIFAR10MultiCompartmentHost(cfg).to(cfg.device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    use_amp = bool(args.amp and str(cfg.device).startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_acc = -1.0
    ckpt_path = os.path.join(cfg.save_dir, "best_host.pt")
    old_config = None
    ckpt_config = None
    history = []
    if args.resume:
        old_config = load_json_if_exists(cfg_path)
        if old_config is None:
            print(f"Warning: previous config not found or unreadable at {cfg_path}")
        loaded_history = load_json_if_exists(history_path)
        if loaded_history is None:
            print(f"Warning: previous history not found or unreadable at {history_path}")
        elif isinstance(loaded_history, list):
            history = loaded_history
            print(f"Loaded previous history entries={len(history)}")
        else:
            print(f"Warning: previous history at {history_path} is not a list; starting from empty history.")

    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=cfg.device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"])
        best_acc = float(ckpt["best_acc"])
        ckpt_config = ckpt.get("config")
        if history:
            trimmed_history = []
            dropped_entries = 0
            for row in history:
                row_epoch = row.get("epoch") if isinstance(row, dict) else None
                if isinstance(row_epoch, int) and row_epoch <= start_epoch:
                    trimmed_history.append(row)
                elif isinstance(row_epoch, int):
                    dropped_entries += 1
                else:
                    trimmed_history.append(row)
            if dropped_entries > 0:
                print(f"Warning: dropped {dropped_entries} history entries newer than checkpoint epoch.")
            history = trimmed_history
        print(f"Resumed from epoch={start_epoch}")
        print(f"Previous best_acc={best_acc:.2f}%")
        resume_meta = {
            "resumed_from_ckpt": os.path.abspath(ckpt_path),
            "resumed_from_epoch": start_epoch,
            "previous_best_acc": best_acc,
            "previous_config_found": bool(old_config is not None),
            "checkpoint_config_found": bool(ckpt_config is not None),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        save_json_atomic(resume_meta_path, resume_meta)
        print(f"Resume metadata saved to {resume_meta_path}")
    elif args.resume:
        print(f"Warning: resume requested but checkpoint not found at {ckpt_path}; starting a fresh run.")
        history = []

    save_json_atomic(cfg_path, cfg.to_dict())
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        correct = 0
        total = 0
        loss_meter = 0.0
        rate_meter = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}")
        for images, targets in pbar:
            images = images.to(cfg.device)
            targets = targets.to(cfg.device)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits, aux = model(images)
                loss = criterion(logits, targets)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            pred = logits.argmax(dim=1)
            correct += pred.eq(targets).sum().item()
            total += targets.size(0)
            loss_meter += loss.item() * targets.size(0)
            rate_meter += aux["hidden_rate"].mean().item() * targets.size(0)
            pbar.set_postfix({
                "loss": f"{loss_meter / max(total, 1):.4f}",
                "acc": f"{100.0 * correct / max(total, 1):.2f}%",
                "rate": f"{rate_meter / max(total, 1):.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            })

        scheduler.step()
        test_acc, test_rate = evaluate(model, test_loader, cfg.device)
        history.append({
            "epoch": epoch + 1,
            "train_acc": 100.0 * correct / max(total, 1),
            "train_loss": loss_meter / max(total, 1),
            "test_acc": test_acc,
            "test_rate": test_rate,
        })

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_acc": best_acc,
                "config": cfg.to_dict(),
            }, ckpt_path)

        print(
            f"[Epoch {epoch + 1:03d}] test_acc={test_acc:.2f}% | hidden_rate={test_rate:.4f} | "
            f"best={best_acc:.2f}%"
        )

    save_json_atomic(history_path, history)

    print(f"\nSaved best checkpoint to: {ckpt_path}")


if __name__ == "__main__":
    main()
