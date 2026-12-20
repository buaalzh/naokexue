import torch
import torch.nn as nn
import torch.nn.functional as F

from .compartment_LIF import SingleCompartmentNeuron
from .surrogate import spike_fn


class ConvFeatureStem(nn.Module):
    def __init__(self, out_dim: int = 384, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 384, 3, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(384, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(512, out_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )

    def forward(self, x):
        x = self.features(x)
        return self.fc(x)


class CIFAR10MultiCompartmentHostLIF(nn.Module):
    """Front-end encoder plus multi-compartment recurrent decision core."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.device

        self.feature_dim = int(config.feature_dim)
        self.hidden_dim = int(config.hidden_dim)
        self.n_output = int(config.n_output)
        self.T = int(config.T)

        self.slow_alpha = float(getattr(config, "slow_alpha", 0.15))
        self.encoder_rate_scale = float(getattr(config, "encoder_rate_scale", 1.15))
        self.fast_bias = float(getattr(config, "fast_bias", 1.5))
        self.slow_bias = float(getattr(config, "slow_bias", 1.0))

        self.stem = ConvFeatureStem(out_dim=self.feature_dim, dropout=float(getattr(config, "dropout", 0.1)))
        self.fast_head = nn.Linear(self.feature_dim, self.feature_dim)
        self.slow_head = nn.Linear(self.feature_dim, self.feature_dim)

        self.W_in_fast = nn.Parameter(torch.randn(self.feature_dim, self.hidden_dim, device=self.device) * 0.05)
        self.W_in_slow = nn.Parameter(torch.randn(self.feature_dim, self.hidden_dim, device=self.device) * 0.05)
        self.W_rec = nn.Parameter(torch.randn(self.hidden_dim, self.hidden_dim, device=self.device) * 0.01)
        self.W_out = nn.Parameter(torch.randn(self.hidden_dim, self.n_output, device=self.device) * 0.05)
        self.b_out = nn.Parameter(torch.zeros(self.n_output, device=self.device))
        self._init_parameters()

        # 原三舱室神经元替换为单舱室神经元
        self.neurons = SingleCompartmentNeuron(
            self.hidden_dim,
            dt=float(config.dt),
            device=self.device,
            max_sub_dt=float(getattr(config, "compartment_max_sub_dt", 1.0)),
            use_nmda=bool(getattr(config, "use_lightweight_nmda", True)),
            nmda_tau=float(getattr(config, "nmda_tau", 120.0)),
            nmda_alpha=float(getattr(config, "nmda_alpha", 0.2)),
            nmda_init_g=float(getattr(config, "nmda_init_g", 0.35)),
            nmda_ca_coupling=float(getattr(config, "nmda_ca_coupling", 3e-6)),
        )

        self.tau_out = float(getattr(config, "tau_out", 20.0))
        self.out_v_th = float(getattr(config, "out_v_th", 0.4))
        self.readout_mode = str(getattr(config, "readout_mode", "hybrid")).lower()
        self.hybrid_spike_weight = float(getattr(config, "hybrid_spike_weight", 0.30))
        self.V_out = None

    def _init_parameters(self):
        nn.init.xavier_uniform_(self.W_in_fast)
        nn.init.xavier_uniform_(self.W_in_slow)
        nn.init.xavier_uniform_(self.W_rec)
        self.W_rec.data.mul_(0.25)
        nn.init.xavier_uniform_(self.W_out)
        nn.init.zeros_(self.b_out)

    def reset_state(self, batch_size: int):
        self.neurons.reset(batch_size)
        self.V_out = torch.zeros(batch_size, self.n_output, device=self.device)

    def _prepare_forward_state(self, batch_size: int):
        self.neurons.reset(batch_size)
        self.V_out = torch.zeros(batch_size, self.n_output, device=self.device)

    def _encode_features(self, images: torch.Tensor):
        feat = self.stem(images)
        fast_prob = torch.sigmoid(self.fast_head(feat) * self.encoder_rate_scale - self.fast_bias)
        slow_base = torch.sigmoid(self.slow_head(feat) * self.encoder_rate_scale - self.slow_bias)
        return fast_prob, slow_base

    def forward(self, images: torch.Tensor):
        images = images.to(self.device)
        batch_size = images.shape[0]
        fast_prob, slow_base = self._encode_features(images)
        self._prepare_forward_state(batch_size)

        last_spike = torch.zeros(batch_size, self.hidden_dim, device=self.device)
        slow_state = torch.zeros(batch_size, self.feature_dim, device=self.device)
        spk_count = torch.zeros(batch_size, self.n_output, device=self.device)
        hidden_spk_sum = torch.zeros(batch_size, self.hidden_dim, device=self.device)
        v_accum = torch.zeros(batch_size, self.n_output, device=self.device)
        nmda_sum = 0.0

        for _ in range(self.T):
            if self.training:
                fast_spike = (torch.rand_like(fast_prob) < fast_prob).float()
            else:
                fast_spike = (fast_prob > 0.5).float()
            slow_state = slow_state + self.slow_alpha * (slow_base - slow_state)

            I_fast = F.linear(fast_spike, self.W_in_fast.t())
            I_slow = F.linear(slow_state, self.W_in_slow.t())
            I_rec = F.linear(last_spike, self.W_rec.t())
            nmda_drive = torch.sigmoid(I_slow)

            spike, _, _, _, extra = self.neurons(
                I_ext_soma=I_fast + I_rec,
                I_ext_prox=torch.zeros_like(I_fast),
                I_ext_dist=I_slow,
                nmda_drive=nmda_drive,
                return_currents=True,
            )
            last_spike = spike
            hidden_spk_sum = hidden_spk_sum + spike
            nmda_sum = nmda_sum + float(extra["I_NMDA_mean"].detach())

            I_out = F.linear(spike, self.W_out.t())
            dV = (-self.V_out + I_out) / self.tau_out
            self.V_out = self.V_out + dV * float(self.config.dt)
            v_accum = v_accum + self.V_out
            spk_out = spike_fn(self.V_out - self.out_v_th)
            self.V_out = self.V_out - spk_out
            spk_count = spk_count + spk_out

        rate_spk = spk_count / float(self.T)
        rate_v = v_accum / float(self.T)
        a = float(min(max(self.hybrid_spike_weight, 0.0), 1.0))
        if self.readout_mode == "spike":
            logits = rate_spk + self.b_out.unsqueeze(0)
        elif self.readout_mode == "voltage":
            logits = rate_v + self.b_out.unsqueeze(0)
        else:
            logits = (1.0 - a) * rate_v + a * rate_spk + self.b_out.unsqueeze(0)

        aux = {
            "spk_count": spk_count,
            "hidden_rate": hidden_spk_sum / float(self.T),
            "v_out_mean": rate_v,
            "nmda_mean": torch.tensor(nmda_sum / max(self.T, 1), device=self.device),
            "fast_prob_mean": fast_prob.mean().detach(),
            "slow_base_mean": slow_base.mean().detach(),
        }
        return logits, aux
