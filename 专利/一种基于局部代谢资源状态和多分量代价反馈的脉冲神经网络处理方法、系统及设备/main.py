"""图像分类训练、评估与单图推理。"""

import argparse
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from config import Config, preset
from data import CIFAR, image_transform, make_loader
from engine import predict, run_epoch
from model import ATPSpikingCNN


def load_model(path, device, preset_costs=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config.from_dict(checkpoint["config"])
    if preset_costs:
        if cfg.variant == "gated":
            raise ValueError("门控模型的代价参与状态反馈，评估时不能替换")
        ref = preset(cfg.dataset).neuron
        neuron = replace(cfg.neuron, c_spike=ref.c_spike, c_syn=ref.c_syn,
                         c_nak=ref.c_nak, c_leak=ref.c_leak, syn_norm_scale=ref.syn_norm_scale)
        cfg = replace(cfg, neuron=neuron)
    model = ATPSpikingCNN(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval()


def save_model(path, model, epoch):
    temporary = path.with_suffix(".tmp")
    torch.save({"config": asdict(model.cfg), "epoch": epoch,
                "model": model.state_dict()}, temporary)
    temporary.replace(path)


def fit(model, train_loader, test_loader, device, output, amp):
    cfg = model.cfg
    output.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.t_max)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best = -1.0
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, cfg.epochs + 1):
            train = run_epoch(model, train_loader, device, optimizer, scaler)
            test = run_epoch(model, test_loader, device, scaler=scaler)
            row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                   "train": train, "test": test}
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            save_model(output / "last.pt", model, epoch)
            if test["accuracy_pct"] > best:
                best = test["accuracy_pct"]
                save_model(output / "best.pt", model, epoch)
            print(f"{epoch}/{cfg.epochs}  loss={train['loss']:.6f}  "
                  f"test={test['accuracy_pct']:.2f}%  cost={test['total_cost']:.3f}",
                  flush=True)
            scheduler.step()


def parse_args():
    parser = argparse.ArgumentParser(description="局部代谢资源调节脉冲网络")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="训练并记录每轮指标")
    evaluate = commands.add_parser("evaluate", help="在测试集评估权重")
    infer = commands.add_parser("predict", help="单张图片分类")
    for command in (train, evaluate, infer):
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for command in (train, evaluate):
        command.add_argument("--data-root", type=Path, required=True,
                             help="包含 cifar10 或 cifar100 子目录的数据根目录")
        command.add_argument("--download", action="store_true", help="允许下载数据集")
        command.add_argument("--batch-size", type=int)
        command.add_argument("--workers", type=int, default=0)
        command.add_argument("--amp", action="store_true", help="启用 CUDA 混合精度")
    for command in (evaluate, infer):
        command.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--dataset", choices=CIFAR, default="cifar10")
    train.add_argument("--variant", choices=("lif", "plain", "gated"), default="gated",
                       help="常规 LIF、仅维护资源状态、完整资源调节")
    train.add_argument("--task", choices=("mse_onehot", "cross_entropy"), default="mse_onehot")
    train.add_argument("--epochs", type=int)
    train.add_argument("--output", type=Path, required=True, help="新建的训练结果目录")
    evaluate.add_argument("--preset-costs", action="store_true",
                          help="仅对非门控对照使用相应数据集的统一代价系数")
    infer.add_argument("--image", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    if args.command == "predict":
        model = load_model(args.checkpoint, device)
        with Image.open(args.image) as image:
            rgb = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
            x = image_transform(model.cfg.dataset)(rgb)
        print(json.dumps(predict(model, x), allow_nan=False))
        return

    if args.amp and device.type != "cuda":
        raise ValueError("混合精度模式需要 CUDA")
    if args.command == "train":
        cfg = preset(args.dataset, args.variant)
        cfg = replace(cfg, task=args.task, epochs=cfg.epochs if args.epochs is None else args.epochs)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
    else:
        model = load_model(args.checkpoint, device, args.preset_costs)
        cfg = model.cfg
    if args.batch_size is not None:
        cfg = replace(cfg, batch_size=args.batch_size)
    test = make_loader(cfg, args.data_root, False, args.workers, args.download)
    if args.command == "train":
        train = make_loader(cfg, args.data_root, True, args.workers, args.download)
        fit(ATPSpikingCNN(cfg).to(device), train, test, device, args.output, args.amp)
    else:
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
        metrics = run_epoch(model, test, device, scaler=scaler)
        print(json.dumps({"config": asdict(cfg), "test": metrics}, allow_nan=False))


if __name__ == "__main__":
    main()
