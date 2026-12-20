import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from mc_dcsnn.data import IMAGE_SUFFIXES, image_transform
from mc_dcsnn.runtime import choose_device, load_checkpoint, write_json


def main():
    parser = argparse.ArgumentParser(description="Predict defect classes from output firing rates")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    if args.input.is_file() and args.input.suffix.lower() in IMAGE_SUFFIXES:
        paths = [args.input]
    elif args.input.is_dir():
        paths = sorted(p for p in args.input.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    else:
        raise FileNotFoundError(f"Image file or directory does not exist: {args.input}")
    if not paths:
        raise ValueError("Input contains no supported images")
    device = choose_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    transform = image_transform(checkpoint["image_size"])
    results = []
    with torch.inference_mode():
        for start in range(0, len(paths), args.batch_size):
            batch_paths = paths[start:start + args.batch_size]
            images = []
            for path in batch_paths:
                with Image.open(path) as source:
                    images.append(transform(source.convert("L")))
            rates = model.firing_rates(torch.stack(images).to(device)).cpu()
            for path, rate in zip(batch_paths, rates):
                maximum = rate.max()
                winners = torch.nonzero(rate == maximum, as_tuple=False).flatten().tolist()
                results.append({
                    "image": str(path), "class_index": winners[0], "class_name": checkpoint["classes"][winners[0]],
                    "firing_rates": rate.tolist(), "tied_classes": [checkpoint["classes"][i] for i in winners],
                    "silent": bool(maximum.item() == 0),
                })
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
