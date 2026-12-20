"""Train the fixed 16-frame model on a local split.

python train.py gesture ibmGestureTrain gesture.pt --device cuda
python train.py cifar cifar_train cifar.pt --device cuda
python train.py npz train.npz model.pt --variant lif

NPZ fields: frames [N,16,2,128,128], labels [N], classes (scalar).
Gesture expects Tonic user directories with class-indexed .npy files.
CIFAR10-DVS expects separate class directories with Tonic .aedat4 files.
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from events import load
from mcm_snn import MCMSNN, objective, optimizer


def shift(frames, generator):
    n, t = frames.shape[:2]
    offset = torch.randint(1, 4, (n,), generator=generator)
    offset[torch.rand(n, generator=generator) >= 0.5] = 0
    return frames[torch.arange(n)[:, None], (torch.arange(t) - offset[:, None]) % t]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("format", choices=["npz", "gesture", "cifar"])
    p.add_argument("split", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--variance",
        type=float,
        default=0.01,
        help="Temporal variance weight, unspecified in the paper",
    )
    p.add_argument("--variant", choices=["mcm", "lif", "avg"], default="mcm")
    args = p.parse_args()
    if args.output.exists() or min(args.batch, args.epochs) < 1 or args.variance < 0:
        p.error("Check output path, epochs, batch size and regularization")
    dataset, classes = load(args.split, args.format)
    generator = torch.Generator().manual_seed(args.seed)
    augmentation = torch.Generator().manual_seed(args.seed + 1)
    loader = DataLoader(
        dataset, batch_size=args.batch, shuffle=True, generator=generator
    )
    torch.manual_seed(args.seed)
    model = MCMSNN(classes, args.variant).to(args.device)
    torch.manual_seed(args.seed + 2)  # Dropout independent of model initialization.
    opt = optimizer(model)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    for epoch in range(args.epochs):
        total = 0.0
        correct = 0
        for frames, y in loader:
            frames = shift(frames, augmentation).transpose(0, 1).to(args.device)
            y = y.to(args.device)
            opt.zero_grad(set_to_none=True)
            result = model(frames)
            loss = objective(result, y, args.variance)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += loss.item() * len(y)
            correct += int((result[0].argmax(-1) == y).sum())
        schedule.step()
        print(
            f"Epoch {epoch+1} loss={total/len(dataset):.5f} online_accuracy={correct/len(dataset):.4f}",
            flush=True,
        )
    with args.output.open("xb") as out:
        torch.save(
            dict(
                state=model.state_dict(),
                variant=args.variant,
                classes=classes,
                epochs=args.epochs,
                seed=args.seed,
                variance=args.variance,
                batch=args.batch,
            ),
            out,
        )


if __name__ == "__main__":
    main()
