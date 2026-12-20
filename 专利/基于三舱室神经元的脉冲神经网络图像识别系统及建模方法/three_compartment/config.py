from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class ModelConfig:
    in_channels: int = 3
    num_classes: int = 10
    feature_dim: int = 384
    hidden_dim: int = 768
    steps: int = 6
    dt: float = 1.0
    max_sub_dt: float = 0.25
    capacitance_soma: float = 1.0
    capacitance_proximal: float = 1.0
    capacitance_distal: float = 1.0
    soma_area_ratio: float = 0.5
    slow_alpha: float = 0.15
    fast_scale: float = 1.15
    slow_scale: float = 1.15
    fast_bias: float = 1.5
    slow_bias: float = 1.0
    eval_threshold: float = 0.5
    dropout: float = 0.1
    tau_output: float = 12.0
    output_threshold: float = 0.05
    initial_spike_weight: float = 0.1
    sigmoid_beta: float = 4.0
    superspike_beta: float = 10.0
    superspike_gamma: float = 1.0
    tau_bap: float = 5.0
    refractory_ms: float = 2.0
    proximal_recurrence: bool = False

    def __post_init__(self):
        for name in ("num_classes", "feature_dim", "hidden_dim", "steps"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_classes < 2 or self.in_channels not in (1, 3):
            raise ValueError("Use at least two classes and one or three input channels")
        for name in ("dt", "max_sub_dt", "capacitance_soma", "capacitance_proximal",
                     "capacitance_distal", "soma_area_ratio", "tau_output", "tau_bap",
                     "output_threshold", "sigmoid_beta", "superspike_beta", "superspike_gamma"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("slow_alpha", "initial_spike_weight"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be between zero and one")
        if not 0 <= self.dropout < 1 or not 0 <= self.eval_threshold <= 1:
            raise ValueError("Invalid dropout or encoding threshold")
        if not math.isfinite(self.refractory_ms) or self.refractory_ms < 0:
            raise ValueError("Invalid refractory duration")

    def to_dict(self):
        return asdict(self)
