import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from three_compartment import ModelConfig, ThreeCompartmentClassifier
from three_compartment.data import DataConfig, image_transform
from three_compartment.experiment import set_seed, source_digest


def main():
    parser = argparse.ArgumentParser(description="Classify one RGB, grayscale or reconstructed image")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["source_sha256"] != source_digest():
        raise ValueError("Checkpoint source differs from this implementation")
    settings = checkpoint["settings"]
    set_seed(settings["training"]["seed"])
    cfg = ModelConfig(**settings["model"])
    device = torch.device(args.device)
    model = ThreeCompartmentClassifier(cfg).to(device).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    batch = image_transform(DataConfig(**settings["data"]), False)(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        scores, _ = model(batch)
        prediction = scores.argmax(1).item()
    labels = {v: k for k, v in checkpoint["train_metadata"]["class_to_idx"].items()}
    print(json.dumps({"image": str(Path(args.image).resolve()), "class_index": prediction,
                      "class_name": labels[prediction], "scores": scores[0].cpu().tolist()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
