"""Evaluate one checkpoint and optionally sweep the Figure 2 severities.

python evaluate.py gesture ibmGestureTest gesture.pt results.npz --device cuda --sweep
Timing covers in-memory forward passes with device synchronization, excluding
file access, binning and transfer. The median batch time is divided by batch size.
"""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from events import load
from mcm_snn import MCMSNN

LEVELS = {
    "drop": (0.1, 0.2, 0.3, 0.4, 0.5),
    "occlude": (0.05, 0.1, 0.15, 0.2, 0.3),
    "flip": (0.05, 0.1, 0.15, 0.2, 0.3),
}


def perturb(x, kind, level, rng):
    """Keep the window fixed. Zero dropped frames; mask a fixed square per clip.
    For polarity flips sample independent binomial counts at each pixel and time.
    """
    if kind == "clean":
        return x
    b, t, _, h, w = x.shape
    if kind == "drop":
        mask = torch.rand((b, t), generator=rng) < level
        return x.masked_fill(mask[:, :, None, None, None], 0)
    if kind == "occlude":
        y = x.clone()
        side = round((level * h * w) ** 0.5)
        for clip in y:
            top = int(torch.randint(h - side + 1, (), generator=rng))
            left = int(torch.randint(w - side + 1, (), generator=rng))
            clip[:, :, top : top + side, left : left + side] = 0
        return y
    if kind != "flip":
        raise ValueError(kind)
    if not torch.equal(x, x.round()):
        raise ValueError("Event flips require integer counts")
    moved = torch.binomial(x, torch.full_like(x, level), generator=rng)
    return x - moved + moved.flip(2)


@torch.inference_mode()
def timed(model, x, repeats):
    def sync():
        if x.is_cuda:
            torch.cuda.synchronize(x.device)

    for _ in range(2):
        model(x)
    sync()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        logits = model(x)[0]
        sync()
        times.append((perf_counter() - start) * 1000)
    return logits, median(times)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=["npz", "gesture", "cifar"])
    parser.add_argument("split", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or min(args.repeats, args.batch) < 1:
        parser.error("Choose a fresh output and positive batch size and repeats")
    saved = torch.load(args.model, map_location="cpu", weights_only=True)
    dataset, classes = load(args.split, args.format)
    if classes != saved["classes"]:
        parser.error("Class count mismatch")
    model = MCMSNN(classes, saved["variant"])
    model.load_state_dict(saved["state"])
    model.to(args.device).eval()
    conditions = [("clean", 0.0)]
    if args.sweep:
        conditions.extend((k, v) for k, values in LEVELS.items() for v in values)
    generators = [
        torch.Generator().manual_seed(args.seed + i) for i in range(len(conditions))
    ]
    outputs = [[] for _ in conditions]
    labels = []
    times = []
    for frames, y in DataLoader(dataset, batch_size=args.batch):
        labels.append(y)
        for j, (kind, level) in enumerate(conditions):
            x = (
                perturb(frames, kind, level, generators[j])
                .transpose(0, 1)
                .to(args.device)
            )
            if j == 0:
                scores, ms = timed(model, x, args.repeats)
                times.append(ms)
            else:
                scores = model(x)[0]
            outputs[j].append(scores.cpu())
    logits = torch.stack([torch.cat(batches) for batches in outputs])
    if not torch.isfinite(logits).all():
        raise ArithmeticError("Nonfinite output")
    y = torch.cat(labels)
    correct = (logits.argmax(-1) == y).sum(-1)
    names = [f"{k}_{v:g}" for k, v in conditions]
    print(saved["variant"], "ms/sample", sum(times) / len(y))
    for condition, n in zip(names, correct):
        print(f"{condition} {n.item()}/{len(y)} ({100*n.item()/len(y):.2f}%)")
    with args.output.open("xb") as out:
        np.savez_compressed(
            out,
            conditions=names,
            logits=logits.numpy(),
            labels=y.numpy(),
            batch_ms=times,
            batch=args.batch,
            seed=args.seed,
            variant=saved["variant"],
            repeats=args.repeats,
            device=args.device,
            samples=[str(f.relative_to(dataset.folder)) for f in dataset.files]
            if hasattr(dataset, "files")
            else np.arange(len(y)),
        )


if __name__ == "__main__":
    main()
