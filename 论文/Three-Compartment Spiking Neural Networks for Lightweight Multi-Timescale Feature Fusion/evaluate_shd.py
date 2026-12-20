import argparse
import json
import os

import torch

from multicomp_cifar10.configs import SHDMultiCompartmentConfig
from multicomp_cifar10.datasets import build_shd_loaders
from multicomp_cifar10.models import SHDMultiCompartmentHost
from multicomp_cifar10.utils import set_seed
from train_shd_host import evaluate


def load_config_from_checkpoint(ckpt_path: str) -> SHDMultiCompartmentConfig:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = SHDMultiCompartmentConfig()
    saved_cfg = ckpt.get("config", {})
    for key, value in saved_cfg.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved SHD host checkpoint on val/test splits.")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--split", type=str, choices=("val", "test", "both"), default="both")
    parser.add_argument("--train_subset_size", type=int, default=None)
    parser.add_argument("--val_subset_size", type=int, default=None)
    parser.add_argument("--test_subset_size", type=int, default=None)
    parser.add_argument("--save_json", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config_from_checkpoint(args.ckpt)
    if args.data_root is not None:
        cfg.data_root = args.data_root
    if args.batch_size is not None:
        cfg.batch_size = int(args.batch_size)
    if args.num_workers is not None:
        cfg.num_workers = int(args.num_workers)
    if args.device is not None:
        cfg.device = args.device
    if args.seed is not None:
        cfg.seed = int(args.seed)
    cfg.train_subset_size = args.train_subset_size
    cfg.val_subset_size = args.val_subset_size
    cfg.test_subset_size = args.test_subset_size

    set_seed(cfg.seed)
    loaders = build_shd_loaders(cfg)
    print(
        f"[SHD ckpt] T={cfg.T} | spike_encoding={cfg.spike_encoding} | "
        f"sample_duration_ms={cfg.sample_duration_ms} | input_frontend_type={cfg.input_frontend_type} "
        f"| input_norm_type={cfg.input_norm_type} | readout_mode={cfg.readout_mode}"
    )
    print(
        f"[SHD ckpt] compartment_fusion_state_mode={cfg.compartment_fusion_state_mode} "
        f"| normalize_compartment_fusion_features={cfg.normalize_compartment_fusion_features} "
        f"| shd_fast_input_scale={cfg.shd_fast_input_scale} | shd_slow_input_scale={cfg.shd_slow_input_scale}"
    )

    model = SHDMultiCompartmentHost(cfg).to(cfg.device)
    ckpt = torch.load(args.ckpt, map_location=cfg.device)
    model.load_state_dict(ckpt["model"])

    results = {
        "ckpt": os.path.abspath(args.ckpt),
        "split": args.split,
        "device": cfg.device,
        "seed": cfg.seed,
    }

    if args.split in ("val", "both"):
        val_acc, val_rate, val_loss = evaluate(model, loaders.val_loader, cfg.device)
        results["val_acc"] = val_acc
        results["val_loss"] = val_loss
        results["val_rate"] = val_rate
        print(f"[val] acc={val_acc:.2f}% loss={val_loss:.4f} rate={val_rate:.4f}")

    if args.split in ("test", "both"):
        test_acc, test_rate, test_loss = evaluate(model, loaders.test_loader, cfg.device)
        results["test_acc"] = test_acc
        results["test_loss"] = test_loss
        results["test_rate"] = test_rate
        print(f"[test] acc={test_acc:.2f}% loss={test_loss:.4f} rate={test_rate:.4f}")

    if args.save_json is not None:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
