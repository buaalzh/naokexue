from __future__ import annotations

import warnings
from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset


def _bin_events(
    times: torch.Tensor,
    units: torch.Tensor,
    time_steps: int,
    input_dim: int,
    normalization: str = "sample_max",
    time_scale: float | None = None,
    clip_max: float | None = 1.0,
) -> torch.Tensor:
    sequence = torch.zeros(time_steps, input_dim, dtype=torch.float32)
    if times.numel() == 0:
        return sequence
    normalization = normalization.lower()
    if normalization == "sample_max":
        duration = max(float(times.max().item()), 1e-6)
    elif normalization == "fixed_duration":
        if time_scale is None:
            raise ValueError("time_scale must be provided when normalization='fixed_duration'")
        duration = max(float(time_scale), 1e-6)
    else:
        raise ValueError(f"Unsupported time normalization: {normalization}")

    bins = torch.clamp((times / duration * (time_steps - 1)).long(), 0, time_steps - 1)
    units = torch.clamp(units.long(), 0, input_dim - 1)
    sequence.index_put_((bins, units), torch.ones_like(times, dtype=torch.float32), accumulate=True)
    if clip_max is not None:
        sequence = sequence.clamp(max=float(clip_max))
    return sequence


class SHDSequenceDataset(Dataset):
    def __init__(
        self,
        h5_path: str | Path,
        time_steps: int,
        input_dim: int,
        normalization: str = "sample_max",
        time_scale: float | None = None,
        clip_max: float | None = 1.0,
    ) -> None:
        self.h5_path = Path(h5_path)
        self.time_steps = time_steps
        self.input_dim = input_dim
        self.normalization = normalization
        self.time_scale = time_scale
        self.clip_max = clip_max

        with h5py.File(self.h5_path, "r") as handle:
            self.labels = torch.tensor(handle["labels"][:], dtype=torch.long)
            times_group = handle["spikes"]["times"]
            units_group = handle["spikes"]["units"]
            self.times = [torch.tensor(times_group[idx]) for idx in range(len(self.labels))]
            self.units = [torch.tensor(units_group[idx]) for idx in range(len(self.labels))]
        if self.normalization == "fixed_duration" and self.time_scale is None:
            max_observed = max((float(times.max().item()) for times in self.times if times.numel() > 0), default=1.0)
            self.time_scale = max(max_observed, 1e-6)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        seq = _bin_events(
            self.times[index],
            self.units[index],
            self.time_steps,
            self.input_dim,
            normalization=self.normalization,
            time_scale=self.time_scale,
            clip_max=self.clip_max,
        )
        return seq, int(self.labels[index].item())


class SyntheticSHDLikeDataset(Dataset):
    def __init__(
        self,
        size: int,
        time_steps: int,
        input_dim: int,
        num_classes: int,
        seed: int = 7,
    ) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.inputs: list[torch.Tensor] = []
        self.targets: list[int] = []
        block = max(input_dim // num_classes, 1)

        for index in range(size):
            label = index % num_classes
            sequence = torch.zeros(time_steps, input_dim, dtype=torch.float32)
            center_unit = min(label * block + block // 2, input_dim - 1)
            phase = (label * 3) % max(time_steps, 1)
            for local_offset in range(-2, 3):
                unit = int(max(0, min(input_dim - 1, center_unit + local_offset)))
                time_center = (phase + 2 * local_offset + time_steps) % time_steps
                window = torch.arange(time_steps)
                probability = torch.exp(-0.5 * ((window - time_center).float() / 3.0) ** 2)
                spikes = torch.bernoulli((0.65 * probability).clamp(0, 1), generator=generator)
                sequence[:, unit] = torch.maximum(sequence[:, unit], spikes)
            noise_units = torch.randint(0, input_dim, size=(12,), generator=generator)
            noise_times = torch.randint(0, time_steps, size=(12,), generator=generator)
            sequence[noise_times, noise_units] = 1.0
            self.inputs.append(sequence)
            self.targets.append(label)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.inputs[index], self.targets[index]


def build_event_dataset(dataset_cfg: dict, train: bool) -> tuple[Dataset, dict]:
    root = Path(dataset_cfg["root"])
    time_steps = int(dataset_cfg["time_steps"])
    input_dim = int(dataset_cfg.get("input_dim", 700))
    num_classes = int(dataset_cfg.get("num_classes", 20))
    fallback = bool(dataset_cfg.get("fallback_to_synthetic", False))
    normalization = str(dataset_cfg.get("time_normalization", "sample_max"))
    time_scale = dataset_cfg.get("time_scale")
    clip_max = dataset_cfg.get("clip_max", 1.0)

    split_name = "train" if train else "test"
    h5_path = root / f"shd_{split_name}.h5"
    info = {
        "num_classes": num_classes,
        "input_dim": input_dim,
        "time_steps": time_steps,
        "fallback_used": False,
        "time_normalization": normalization,
        "time_scale": time_scale,
    }
    if h5_path.exists():
        dataset = SHDSequenceDataset(
            h5_path=h5_path,
            time_steps=time_steps,
            input_dim=input_dim,
            normalization=normalization,
            time_scale=None if time_scale is None else float(time_scale),
            clip_max=None if clip_max is None else float(clip_max),
        )
        info["time_normalization"] = normalization
        info["time_scale"] = getattr(dataset, "time_scale", time_scale)
        info[f"{split_name}_h5_path"] = str(h5_path)
        return dataset, info

    if not fallback:
        raise FileNotFoundError(f"Missing SHD file: {h5_path}")

    warnings.warn(
        f"Using synthetic SHD fallback because {h5_path} is missing. "
        "This run must not be used as a real-SHD result.",
        RuntimeWarning,
        stacklevel=2,
    )
    size_key = "synthetic_train_size" if train else "synthetic_test_size"
    size = int(dataset_cfg.get(size_key, 1024))
    dataset = SyntheticSHDLikeDataset(
        size=size,
        time_steps=time_steps,
        input_dim=input_dim,
        num_classes=num_classes,
        seed=int(dataset_cfg.get("seed", 7)) + (0 if train else 10_000),
    )
    info["fallback_used"] = True
    info["fallback_reason"] = f"missing {h5_path}"
    return dataset, info
