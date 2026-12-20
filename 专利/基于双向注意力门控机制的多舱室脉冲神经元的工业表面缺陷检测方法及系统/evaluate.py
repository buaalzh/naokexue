import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from mc_dcsnn.data import SurfaceDataset, discover_samples, image_transform, validate_split
from mc_dcsnn.engine import evaluate
from mc_dcsnn.runtime import choose_device, load_checkpoint, write_json


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved split with checkpoint class labels")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=("neu-cls", "xsdd"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers must be nonnegative")
    device = choose_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    classes, samples = discover_samples(args.data_root, args.dataset)
    split = checkpoint["split"]
    validate_split(split, classes, samples)
    if checkpoint["classes"] != classes:
        raise ValueError("Dataset classes do not match the checkpoint")
    dataset = SurfaceDataset(args.data_root, samples, split[args.split], image_transform(checkpoint["image_size"]))
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
    result = evaluate(model, loader, device)
    result.update({"split": args.split, "classes": classes, "checkpoint_epoch": checkpoint["epoch"]})
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
