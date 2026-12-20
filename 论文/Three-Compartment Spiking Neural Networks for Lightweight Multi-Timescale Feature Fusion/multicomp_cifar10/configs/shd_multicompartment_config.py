from dataclasses import asdict, dataclass
import json

import torch


@dataclass
class SHDMultiCompartmentConfig:
    """Source defaults for SHD experiments; actual run values come from CLI or saved checkpoints."""

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    data_root: str = "./data"
    save_dir: str = "./runs/shd_host_seed0"

    dataset_name: str = "shd"
    num_classes: int = 20
    n_output: int = 20
    input_channels: int = 700
    T: int = 200
    batch_size: int = 64
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    num_workers: int = 4
    val_split: float = 0.1

    feature_dim: int = 700
    hidden_dim: int = 512
    input_frontend_type: str = "identity"
    input_dropout: float = 0.0
    input_norm_type: str = "none"
    label_smoothing: float = 0.0
    spike_encoding: str = "count"
    sample_duration_ms: float | None = 1000.0
    train_subset_size: int | None = None
    val_subset_size: int | None = None
    test_subset_size: int | None = None

    dt: float = 1.0
    tau_out: float = 20.0
    out_v_th: float = 0.4
    readout_mode: str = "compartment_fusion"
    hybrid_spike_weight: float = 0.00
    compartment_fusion_state_mode: str = "all"
    normalize_compartment_fusion_features: bool = True

    use_compartment: bool = True
    use_delay: bool = False
    use_lightweight_nmda: bool = True

    nmda_tau: float = 120.0
    nmda_alpha: float = 0.20
    nmda_init_g: float = 0.35
    nmda_ca_coupling: float = 3e-6
    compartment_max_sub_dt: float = 1.0

    slow_alpha: float = 0.15
    shd_fast_input_scale: float = 0.25
    shd_slow_input_scale: float = 0.25
    disable_recurrence_for_debug: bool = False
    debug_linear_probe_on_input: bool = False
    debug_linear_probe_on_hidden_input: bool = False
    debug_probe_true_compartment_state: bool = False
    probe_state_mode: str = "all"
    normalize_compartment_probe_features: bool = False

    def to_dict(self):
        return asdict(self)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
