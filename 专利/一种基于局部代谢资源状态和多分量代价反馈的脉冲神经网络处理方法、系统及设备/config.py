"""网络结构、局部资源动力学与训练参数。"""

from dataclasses import dataclass, fields, replace
from math import isfinite


@dataclass(frozen=True)
class ATPBudgetLIFConfig:
    tau_mem: float = 2.0
    v_th: float = 1.0
    v_reset: float = 0.0
    hard_reset: bool = True
    atan_surrogate: bool = False
    atp_init: float = 0.90
    atp_min: float = 0.0
    atp_max: float = 1.20
    tau_atp: float = 5.0
    k_prod: float = 0.06
    atp_mid: float = 0.70
    atp_slope: float = 4.0
    atp_floor: float = 0.82
    deficit_margin: float = 0.02
    detach_atp_in_gate: bool = True
    c_spike: float = 0.03
    c_syn: float = 0.005
    c_nak: float = 0.02
    c_leak: float = 0.001
    syn_norm_scale: float = 3.0

    def __post_init__(self):
        if not all(isfinite(getattr(self, f.name)) for f in fields(self)):
            raise ValueError("神经元参数必须为有限值")
        if min(self.tau_mem, self.tau_atp, self.syn_norm_scale, self.atp_slope) <= 0:
            raise ValueError("时间常数、归一化尺度和调节斜率必须为正")
        if min(self.c_spike, self.c_syn, self.c_nak, self.c_leak,
               self.k_prod, self.deficit_margin) < 0:
            raise ValueError("代价权重、恢复系数和亏空裕量不能为负")
        if not self.atp_min <= self.atp_init <= self.atp_max or self.atp_min >= self.atp_max:
            raise ValueError("资源初值或截断区间不合法")


@dataclass(frozen=True)
class Config:
    dataset: str = "cifar10"
    variant: str = "gated"
    neuron: ATPBudgetLIFConfig = ATPBudgetLIFConfig()
    steps: int = 8
    channels: int = 256
    input_channels: int = 3
    classes: int = 10
    dropout: float = 0.5
    batch_size: int = 16
    epochs: int = 460
    lr: float = 0.001
    t_max: int = 64
    seed: int = 0
    task: str = "mse_onehot"
    lambda_energy: float = 0.002
    lambda_deficit: float = 0.03

    def __post_init__(self):
        if self.variant not in ("lif", "plain", "gated"):
            raise ValueError("未知神经元类型")
        if min(self.steps, self.channels, self.input_channels, self.classes,
               self.batch_size, self.epochs, self.t_max) < 1:
            raise ValueError("网络尺寸、批次大小、时间步和轮数必须为正")
        if not 0 <= self.dropout < 1 or not 0 < self.lr < float("inf"):
            raise ValueError("无效的失活率或学习率")
        if not all(isfinite(x) and x >= 0 for x in (self.lambda_energy, self.lambda_deficit)):
            raise ValueError("损失权重必须为非负有限值")

    @classmethod
    def from_dict(cls, data):
        if "neuron" in data:
            return cls(**{**data, "neuron": ATPBudgetLIFConfig(**data["neuron"])})
        return _from_flat_config(data)


def preset(dataset="cifar10", variant="gated"):
    cfg = Config(dataset=dataset, variant=variant)
    if dataset == "cifar100":
        neuron = replace(cfg.neuron, atp_floor=0.84, atp_mid=0.40,
                         atp_slope=3.5, tau_atp=6.0, k_prod=0.05)
        cfg = replace(cfg, classes=100, batch_size=32, neuron=neuron,
                      lambda_energy=0.0005, lambda_deficit=0.015)
    elif dataset != "cifar10":
        raise ValueError("只提供 CIFAR-10 和 CIFAR-100 预设")
    if variant != "gated":
        cfg = replace(cfg, lambda_energy=0.0, lambda_deficit=0.0)
    return cfg


def _from_flat_config(data):
    """读取使用平铺参数保存的同结构 CIFAR 权重。"""
    variants = {"lif": "lif", "atp_state_lif": "plain", "atp_gated_lif": "gated"}
    variant = variants.get(data.get("neuron_type"))
    backend = data.get("neuron_backend", "internal")
    if variant == "gated" and not data.get("enable_gate", True):
        variant = "plain"
    if (not variant or data.get("model_name") != "plif_cifar10_net"
            or (backend != "internal" and (variant, backend) != ("lif", "spikingjelly"))
            or not data.get("use_max_pool", True) or not data.get("decay_input", True)
            or (variant != "gated" and (data.get("energy_loss") or data.get("deficit_loss")))):
        raise ValueError("权重的网络结构或神经元动力学不匹配")
    cfg = preset(data["dataset"], variant)
    params = {}
    for field in fields(ATPBudgetLIFConfig):
        key = field.name
        source = key + "_pj" if key.startswith("c_") else key
        if source in data:
            params[key] = data[source]
        elif key.startswith("c_") or key == "tau_mem" or (
                variant != "lif" and key in ("atp_init", "atp_floor", "atp_mid",
                                              "atp_slope", "tau_atp", "k_prod", "deficit_margin")):
            raise ValueError(f"权重缺少配置项: {source}")
    if backend == "spikingjelly":
        params.update(atan_surrogate=True, tau_mem=data["lif_tau"])
    return replace(cfg, neuron=ATPBudgetLIFConfig(**params), steps=data["T"],
                   channels=data["channels"], classes=data["num_classes"],
                   input_channels=data.get("input_channels", 3), task=data["task_loss"],
                   lambda_energy=data.get("lambda_energy", 0.0) if data.get("energy_loss") else 0.0,
                   lambda_deficit=data.get("lambda_deficit", 0.0) if data.get("deficit_loss") else 0.0)
