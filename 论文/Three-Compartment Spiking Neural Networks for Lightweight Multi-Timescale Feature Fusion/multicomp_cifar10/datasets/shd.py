from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset


def _import_tonic():
    try:
        import tonic  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "SHD support requires the optional dependency `tonic`. "
            "Install it with `pip install tonic`."
        ) from exc
    return tonic


def _resolve_field(names: Iterable[str], candidates: tuple[str, ...], fallback_index: int | None = None) -> str:
    names = tuple(names)
    for candidate in candidates:
        if candidate in names:
            return candidate
    if fallback_index is not None and 0 <= fallback_index < len(names):
        return names[fallback_index]
    raise KeyError(f"Could not resolve any of {candidates} from event fields {names}.")


def _events_to_binned_tensor(
    events,
    num_bins: int,
    num_channels: int,
    encoding: str = "binary",
    fixed_duration_us: float | None = None,
) -> torch.Tensor:
    tensor = torch.zeros((int(num_bins), int(num_channels)), dtype=torch.float32)
    if events is None:
        return tensor

    if hasattr(events, "dtype") and getattr(events.dtype, "names", None):
        field_names = events.dtype.names
        t_field = _resolve_field(field_names, ("t", "ts", "time"), fallback_index=0)
        x_field = _resolve_field(field_names, ("x", "addr", "channel", "unit"), fallback_index=1)
        times = np.asarray(events[t_field], dtype=np.float64)
        channels = np.asarray(events[x_field], dtype=np.int64)
    else:
        arr = np.asarray(events)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError("Unsupported SHD event format. Expected a structured array or an array with at least two columns.")
        times = np.asarray(arr[:, 0], dtype=np.float64)
        channels = np.asarray(arr[:, 1], dtype=np.int64)

    if times.size == 0:
        return tensor

    channels = np.clip(channels, 0, int(num_channels) - 1)
    t0 = float(times.min())
    rel_times = times - t0
    if fixed_duration_us is not None and fixed_duration_us > 0:
        duration = float(fixed_duration_us)
    else:
        duration = float(rel_times.max()) + 1.0
    duration = max(duration, 1.0)

    bin_pos = np.floor(rel_times / duration * float(num_bins)).astype(np.int64)
    bin_pos = np.clip(bin_pos, 0, int(num_bins) - 1)

    if str(encoding).lower() == "count":
        np.add.at(tensor.numpy(), (bin_pos, channels), 1.0)
    elif str(encoding).lower() == "binary":
        tensor[torch.from_numpy(bin_pos), torch.from_numpy(channels)] = 1.0
    else:
        raise ValueError(f"Unsupported spike encoding: {encoding}. Expected `binary` or `count`.")
    return tensor


class SHDBinnedDataset(Dataset):
    """Wrap `tonic.datasets.SHD` and discretize each sample into a `[T, C]` spike tensor."""

    def __init__(
        self,
        data_root: str,
        train: bool,
        num_bins: int,
        num_channels: int = 700,
        encoding: str = "binary",
        sample_duration_ms: float | None = None,
    ):
        tonic = _import_tonic()
        self.base_dataset = tonic.datasets.SHD(save_to=data_root, train=bool(train))
        self.num_bins = int(num_bins)
        self.num_channels = int(num_channels)
        self.encoding = str(encoding).lower()
        self.sample_duration_ms = None if sample_duration_ms is None else float(sample_duration_ms)
        self.sample_duration_us = None if sample_duration_ms is None else float(sample_duration_ms) * 1000.0

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int):
        events, target = self.base_dataset[int(index)]
        spikes = _events_to_binned_tensor(
            events=events,
            num_bins=self.num_bins,
            num_channels=self.num_channels,
            encoding=self.encoding,
            fixed_duration_us=self.sample_duration_us,
        )
        return spikes, int(target)


def shd_collate_fn(batch):
    spikes, targets = zip(*batch)
    return torch.stack(spikes, dim=0), torch.as_tensor(targets, dtype=torch.long)


@dataclass
class SHDLoaderBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_size: int
    val_size: int
    test_size: int


def _subset_with_limit(dataset, indices: list[int], limit: int | None):
    if limit is not None and limit > 0:
        indices = indices[: int(limit)]
    return Subset(dataset, indices)


def _describe_time_binning(cfg):
    sample_duration_ms = getattr(cfg, "sample_duration_ms", None)
    if sample_duration_ms is None:
        print("[SHD] time_binning=adaptive_per_sample")
        print(
            "Warning: SHD is using per-sample adaptive time normalization. "
            "This may suppress absolute temporal structure. For first-stage experiments, "
            "a fixed sample_duration_ms is recommended."
        )
    else:
        print(f"[SHD] time_binning=fixed_duration sample_duration_ms={float(sample_duration_ms):.1f}")


def _print_sample_stats(train_ds, train_size: int, val_size: int, test_size: int, cfg):
    try:
        sample_spikes, _ = train_ds[0]
        sample_nonzero = int((sample_spikes > 0).sum().item())
        sample_total_spikes = float(sample_spikes.sum().item())
        mean_active_channels = float((sample_spikes > 0).sum(dim=1).float().mean().item())
        nonzero_ratio = float((sample_spikes > 0).float().mean().item())
        stats_count = min(len(train_ds), 100)
        label_count = min(len(train_ds), 200)
        total_spike_list = []
        nonzero_ratio_list = []
        label_hist = {}

        for idx in range(stats_count):
            spikes_i, _ = train_ds[idx]
            total_spike_list.append(float(spikes_i.sum().item()))
            nonzero_ratio_list.append(float((spikes_i > 0).float().mean().item()))

        for idx in range(label_count):
            _, target_i = train_ds[idx]
            target_i = int(target_i)
            label_hist[target_i] = label_hist.get(target_i, 0) + 1

        mean_total_spikes = float(sum(total_spike_list) / max(len(total_spike_list), 1))
        mean_nonzero_ratio = float(sum(nonzero_ratio_list) / max(len(nonzero_ratio_list), 1))
        label_hist_text = ", ".join(f"{cls}:{label_hist[cls]}" for cls in sorted(label_hist))
        print(
            f"[SHD] sizes train={train_size} val={val_size} test={test_size} | sample_shape={list(sample_spikes.shape)}"
        )
        print(
            f"[SHD] encoding={cfg.spike_encoding} | sample_duration_ms={getattr(cfg, 'sample_duration_ms', None)} "
            f"| T={cfg.T} | C={cfg.input_channels}"
        )
        print(
            f"[SHD] sample_total_spikes={sample_total_spikes:.1f} | sample_nonzero={sample_nonzero} "
            f"| mean_active_channels_per_t={mean_active_channels:.2f} | nonzero_ratio={nonzero_ratio:.6f}"
        )
        print(
            f"[SHD] first_{stats_count}_train mean_total_spikes={mean_total_spikes:.1f} "
            f"| mean_nonzero_ratio={mean_nonzero_ratio:.6f}"
        )
        print(
            f"[SHD] first_{label_count}_train label_hist={label_hist_text if label_hist_text else 'empty'}"
        )
    except Exception as exc:
        print(f"Warning: failed to collect SHD input statistics: {exc}")


def build_shd_loaders(cfg) -> SHDLoaderBundle:
    _describe_time_binning(cfg)
    train_full = SHDBinnedDataset(
        data_root=cfg.data_root,
        train=True,
        num_bins=cfg.T,
        num_channels=cfg.input_channels,
        encoding=cfg.spike_encoding,
        sample_duration_ms=cfg.sample_duration_ms,
    )
    test_full = SHDBinnedDataset(
        data_root=cfg.data_root,
        train=False,
        num_bins=cfg.T,
        num_channels=cfg.input_channels,
        encoding=cfg.spike_encoding,
        sample_duration_ms=cfg.sample_duration_ms,
    )

    total_train = len(train_full)
    val_size = int(round(total_train * float(cfg.val_split)))
    val_size = min(max(val_size, 1), max(total_train - 1, 1))
    train_size = total_train - val_size

    generator = torch.Generator().manual_seed(int(cfg.seed))
    permutation = torch.randperm(total_train, generator=generator).tolist()
    train_indices = permutation[:train_size]
    val_indices = permutation[train_size:]
    test_indices = list(range(len(test_full)))

    train_ds = _subset_with_limit(train_full, train_indices, getattr(cfg, "train_subset_size", None))
    val_ds = _subset_with_limit(train_full, val_indices, getattr(cfg, "val_subset_size", None))
    test_ds = _subset_with_limit(test_full, test_indices, getattr(cfg, "test_subset_size", None))
    _print_sample_stats(train_ds, len(train_ds), len(val_ds), len(test_ds), cfg)

    loader_kwargs = {
        "batch_size": int(cfg.batch_size),
        "num_workers": int(cfg.num_workers),
        "pin_memory": bool(str(cfg.device).startswith("cuda")),
        "persistent_workers": bool(int(cfg.num_workers) > 0),
        "collate_fn": shd_collate_fn,
    }

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)
    return SHDLoaderBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_size=len(train_ds),
        val_size=len(val_ds),
        test_size=len(test_ds),
    )
