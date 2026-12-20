import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from three_compartment import ModelConfig, ThreeCompartmentClassifier
from three_compartment.data import DataConfig, build_data
from three_compartment.experiment import evaluate, runtime_info, save_json, set_seed, source_digest


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint on held-out images")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["source_sha256"] != source_digest():
        raise ValueError("Checkpoint source differs from this implementation")
    settings = checkpoint["settings"]
    data_settings = dict(settings["data"])
    if args.data_root:
        data_settings["root"] = args.data_root
    device = torch.device(args.device)
    set_seed(settings["training"]["seed"])
    dataset, metadata = build_data(DataConfig(**data_settings), args.split)
    expected = checkpoint["train_metadata"]
    if metadata["fingerprint"] != expected["fingerprint"] or metadata["class_to_idx"] != expected["class_to_idx"]:
        raise ValueError("Dataset differs from the checkpoint; evaluate the original held-out split")
    if args.split == "val" and metadata != checkpoint["validation_metadata"]:
        raise ValueError("Validation split changed")
    model = ThreeCompartmentClassifier(ModelConfig(**settings["model"])).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
    report = {"checkpoint": str(Path(args.checkpoint).resolve()), "epoch": checkpoint["epoch"],
              "split": args.split, "data": metadata, "metrics": evaluate(model, loader, device),
              "runtime": runtime_info(device), "training_source_sha256": checkpoint["source_sha256"],
              "evaluation_source_sha256": source_digest()}
    save_json(args.output, report)
    print(f"{args.split}: samples={len(dataset)} accuracy={report['metrics']['accuracy_percent']:.2f}% "
          f"macro_f1={report['metrics']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
