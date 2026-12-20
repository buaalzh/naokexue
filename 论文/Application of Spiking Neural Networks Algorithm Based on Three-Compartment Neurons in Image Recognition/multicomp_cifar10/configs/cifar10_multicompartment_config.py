from dataclasses import dataclass, asdict
import json
import torch


@dataclass
class CIFAR10MultiCompartmentConfig:
    """Source defaults only; real experiments should follow the train command or saved checkpoint config."""
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    data_root: str = "./data"
    save_dir: str = "./runs/cifar10_mc_seed0"

    num_classes: int = 10
    image_size: int = 32
    T: int = 8
    batch_size: int = 128
    epochs: int = 300
    lr: float = 1e-3
    weight_decay: float = 5e-4
    grad_clip: float = 1.0
    num_workers: int = 4

    feature_dim: int = 384
    hidden_dim: int = 768
    n_output: int = 10

    dt: float = 1.0
    tau_out: float = 12.0
    out_v_th: float = 0.25
    readout_mode: str = "hybrid"
    hybrid_spike_weight: float = 0.10

    use_compartment: bool = True
    use_delay: bool = False
    use_lightweight_nmda: bool = True

    nmda_tau: float = 120.0
    nmda_alpha: float = 0.20
    nmda_init_g: float = 0.35
    nmda_ca_coupling: float = 3e-6
    compartment_max_sub_dt: float = 1.0

    encoder_rate_scale: float = 1.15
    slow_alpha: float = 0.15
    fast_bias: float = 1.5
    slow_bias: float = 1.0

    dropout: float = 0.10
    label_smoothing: float = 0.05

    def to_dict(self):
        return asdict(self)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
