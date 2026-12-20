from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class ModelConfig:
    num_classes: int
    time_steps: int = 10
    initial_channels: int = 16
    growth_rate: int = 16
    dense_blocks: int = 5
    tau_basal: float = 2.0
    tau_apical: float = 2.0
    tau_soma: float = 2.0
    tau_lif: float = 2.0
    threshold: float = 1.5
    dropout: float = 0.5

    def __post_init__(self):
        for name in ("num_classes", "time_steps", "initial_channels", "growth_rate", "dense_blocks"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_classes < 2:
            raise ValueError("At least two classes are required")
        for name in ("tau_basal", "tau_apical", "tau_soma", "tau_lif"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 1.0:
                raise ValueError(f"{name} must be finite and greater than 1")
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError("threshold must be finite and positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self):
        return asdict(self)
