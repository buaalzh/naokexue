"""Local event splits. Frame order is ON, OFF."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

CATEGORIES = "airplane automobile bird cat deer dog frog horse ship truck".split()


def frame_events(events, steps, height, width):
    if events.ndim != 2 or events.shape[1] != 4 or not len(events) or steps < 1:
        raise ValueError(
            "Expected nonempty x,y,polarity,time events and positive steps"
        )
    if not np.isfinite(events).all():
        raise ValueError("Nonfinite event")
    x, y, p, t = events.astype(np.float64).T
    if np.any(
        (x < 0)
        | (x >= width)
        | (y < 0)
        | (y >= height)
        | (x != np.floor(x))
        | (y != np.floor(y))
        | ((p != 0) & (p != 1))
    ):
        raise ValueError("Invalid event coordinates or polarity")
    t = t - t.min()
    bins = np.minimum((t / max(t.max(), 1e-12) * steps).astype(int), steps - 1)
    frames = np.zeros((steps, 2, height, width), dtype=np.float32)
    np.add.at(frames, (bins, 1 - p.astype(int), y.astype(int), x.astype(int)), 1)
    return torch.from_numpy(frames)


class EventSplit(Dataset):
    def __init__(self, folder, kind):
        self.kind = kind
        self.folder = Path(folder)
        if kind == "gesture":
            self.files = sorted(self.folder.rglob("*.npy"))
            self.labels = [int(p.stem) for p in self.files]
            self.classes = 11
        elif kind == "cifar":
            self.files = sorted(self.folder.rglob("*.aedat4"))
            self.labels = [CATEGORIES.index(p.parent.name) for p in self.files]
            self.classes = 10
        else:
            raise ValueError(kind)
        if not self.files or min(self.labels) < 0 or max(self.labels) >= self.classes:
            raise ValueError("Missing event files or invalid class IDs")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        if self.kind == "gesture":
            e = np.load(self.files[i], allow_pickle=False)
        else:
            from tonic.io import read_aedat4

            raw = read_aedat4(str(self.files[i]))
            polarity = "p" if "p" in raw.dtype.names else "on"
            e = np.column_stack([raw[k] for k in ("x", "y", polarity, "t")])
        return frame_events(e, 16, 128, 128), self.labels[i]


def load(path, kind):
    if kind != "npz":
        data = EventSplit(path, kind)
        return data, data.classes
    with np.load(path, allow_pickle=False) as d:
        frames = torch.from_numpy(d["frames"]).float()
        labels = torch.from_numpy(d["labels"])
        classes = int(d["classes"].item())
    if (
        frames.shape != (len(frames), 16, 2, 128, 128)
        or not torch.isfinite(frames).all()
        or frames.min() < 0
    ):
        raise ValueError("Expected finite nonnegative N x 16 x 2 x 128 x 128 frames")
    if (
        labels.shape != (len(frames),)
        or labels.is_floating_point()
        or labels.min() < 0
        or labels.max() >= classes
    ):
        raise ValueError("Invalid labels")
    return torch.utils.data.TensorDataset(frames, labels.long()), classes
