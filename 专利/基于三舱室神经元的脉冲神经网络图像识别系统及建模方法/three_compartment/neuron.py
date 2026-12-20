from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig
from .surrogate import superspike


@dataclass
class CompartmentState:
    soma: torch.Tensor
    proximal: torch.Tensor
    distal: torch.Tensor
    sodium_m: torch.Tensor
    sodium_h: torch.Tensor
    potassium_n: torch.Tensor
    calcium_m: torch.Tensor
    calcium: torch.Tensor
    nmda: torch.Tensor
    bap: torch.Tensor
    refractory: torch.Tensor


class ThreeCompartmentNeuron(nn.Module):
    """Ionic dynamics with the coupling signs printed in the specification."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        n = config.hidden_dim
        self.log_g_sp = nn.Parameter(torch.full((n,), math.log(0.2)))
        self.log_g_pd = nn.Parameter(torch.full((n,), math.log(0.2)))
        self.log_g_can = nn.Parameter(torch.full((n,), math.log(0.3)))
        self.log_g_nmda = nn.Parameter(torch.full((n,), math.log(0.35)))

    def initial_state(self, reference):
        zero = torch.zeros_like(reference)
        return CompartmentState(
            soma=zero - 65, proximal=zero - 65, distal=zero - 65,
            sodium_m=zero.clone(), sodium_h=zero + 1,
            potassium_n=zero.clone(), calcium_m=zero.clone(),
            calcium=zero.clone(), nmda=zero.clone(), bap=zero.clone(),
            refractory=zero.clone(),
        )

    @staticmethod
    def _vtrap(x, scale):
        # Continuous value at the removable HH rate singularity x=0.
        scaled = x / scale
        small = scaled.abs() < 1e-4
        safe = torch.where(small, torch.ones_like(scaled), scaled)
        regular = scale * safe / (-torch.expm1(-safe))
        series = scale * (1 + scaled / 2 + scaled.square() / 12)
        return torch.where(small, series, regular)

    def coupling_currents(self, state):
        sp = self.log_g_sp.exp() * (state.soma - state.proximal)
        pd = self.log_g_pd.exp() * (state.proximal - state.distal)
        # These are literal signed terms, not a passive cable reinterpretation.
        return sp / self.config.soma_area_ratio, sp + pd, pd

    def forward(self, soma_current, proximal_current, distal_current, state):
        cfg = self.config
        substeps = max(1, math.ceil(cfg.dt / cfg.max_sub_dt))
        h = cfg.dt / substeps
        s = state
        nmda_current = torch.zeros_like(soma_current)
        decayed_bap = s.bap * math.exp(-cfg.dt / cfg.tau_bap)
        for k in range(substeps):
            v, d = s.soma, s.distal
            am = 0.1 * self._vtrap(v + 35, 10)
            bm = 4 * torch.exp(-(v + 60) / 18)
            ah = 0.07 * torch.exp(-(v + 58) / 20)
            bh = torch.sigmoid((v + 28) / 10)
            an = 0.01 * self._vtrap(v + 34, 10)
            bn = 0.125 * torch.exp(-(v + 44) / 80)
            m = (s.sodium_m + h * (am * (1 - s.sodium_m) - bm * s.sodium_m)).clamp(0, 1)
            sh = (s.sodium_h + h * (ah * (1 - s.sodium_h) - bh * s.sodium_h)).clamp(0, 1)
            n = (s.potassium_n + h * (an * (1 - s.potassium_n) - bn * s.potassium_n)).clamp(0, 1)
            mc = (s.calcium_m + h * (torch.sigmoid((d + 20) / 9) - s.calcium_m)).clamp(0, 1)
            i_na = 30 * m.pow(3) * sh * (v - 60)
            i_k = 15 * n.pow(4) * (v + 75)
            i_ca = 10 * mc.square() * (d - 80)
            nmda = (s.nmda + h * (-s.nmda / 120 + 0.2 * torch.sigmoid(distal_current))).clamp(0, 5)
            mg_block = 1 / (1 + 0.28 * torch.exp(-0.062 * d))
            nmda_current = self.log_g_nmda.exp() * nmda * mg_block * d
            calcium = (s.calcium + h * (5e-6 * F.relu(-i_ca)
                       + 3e-6 * F.relu(-nmda_current) - (s.calcium - 0.05) / 1000)).clamp(0, 1)
            can_activation = calcium.square() / (0.3 ** 2 + calcium.square() + 1e-8)
            i_can = self.log_g_can.exp() * can_activation * d
            bap = state.bap * math.exp(-(k + 1) * h / cfg.tau_bap)
            cs, cp, cd = self.coupling_currents(s)
            ds = (-i_na - i_k - 0.1 * (v + 60) + cs + soma_current) / cfg.capacitance_soma
            dp = (-0.1 * (s.proximal + 60) + cp + proximal_current
                  + 0.8 * bap * (-s.proximal)) / cfg.capacitance_proximal
            dd = (-i_ca - i_can - nmda_current - 0.1 * (d + 60) + cd
                  + distal_current + 0.4 * bap * (-d)) / cfg.capacitance_distal
            s = CompartmentState(
                (v + h * ds).clamp(-100, 50),
                (s.proximal + h * dp).clamp(-100, 50),
                (d + h * dd).clamp(-100, 50),
                m, sh, n, mc, calcium, nmda, bap, s.refractory,
            )
        raw = torch.where(state.refractory > 0, torch.full_like(s.soma, -1e6), s.soma + 50)
        spike = superspike(raw, cfg.superspike_beta, cfg.superspike_gamma)
        hard = spike.detach()
        # Refractory duration excludes firing until the next eligible outer step.
        refractory = torch.where(hard.bool(), torch.full_like(raw, cfg.refractory_ms),
                                 (state.refractory - cfg.dt).clamp_min(0))
        s.soma = torch.where(hard.bool(), torch.full_like(raw, -65), s.soma)
        s.refractory = refractory
        s.bap = decayed_bap + spike
        return spike, s, nmda_current
