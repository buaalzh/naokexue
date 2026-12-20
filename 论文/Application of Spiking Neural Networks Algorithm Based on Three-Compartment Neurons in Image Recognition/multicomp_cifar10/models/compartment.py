import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .surrogate import superspike_fn


class FullMultiCompartmentNeuron(nn.Module):
    """三房室神经元：Soma / Prox / Dist + Ca pool + I_CAN + 轻量 NMDA + BAP。"""

    def __init__(
        self,
        n_neurons: int,
        dt: float = 1.0,
        device: str = "cuda",
        max_sub_dt: float = 1.0,
        use_nmda: bool = True,
        nmda_tau: float = 120.0,
        nmda_alpha: float = 0.20,
        nmda_init_g: float = 0.35,
        nmda_ca_coupling: float = 3e-6,
        astro_clamp_min: float = 0.6,
        astro_clamp_max: float = 1.4,
    ):
        super().__init__()
        self.n_neurons = int(n_neurons)
        self.dt = float(dt)
        self.max_sub_dt = float(max_sub_dt)
        self.device = device
        self.astro_clamp_min = float(astro_clamp_min)
        self.astro_clamp_max = float(astro_clamp_max)

        self.p = 0.5
        self.log_g_sp = nn.Parameter(torch.ones(self.n_neurons, device=device) * np.log(0.2))
        self.log_g_pd = nn.Parameter(torch.ones(self.n_neurons, device=device) * np.log(0.2))

        self.Ca_rest = 0.05
        self.Ca_max = 1.0
        self.tau_Ca_slow = 1000.0
        self.alpha_Ca = 5e-6

        self.K_CAN = 0.3
        self.g_CAN = nn.Parameter(torch.ones(self.n_neurons, device=device) * 0.3)
        self.E_CAN = 0.0

        self.use_nmda = bool(use_nmda)
        self.nmda_tau = float(nmda_tau)
        self.nmda_alpha = float(nmda_alpha)
        self.nmda_ca_coupling = float(nmda_ca_coupling)
        self.log_g_nmda = nn.Parameter(torch.ones(self.n_neurons, device=device) * np.log(max(nmda_init_g, 1e-4)))
        self.E_exc = 0.0
        self.g_nmda_state = None

        self.tau_bap = 5.0
        self.E_bap = 0.0
        self.g_bap_prox = 0.8
        self.g_bap_dist = 0.4
        self.bap_amp = 1.0

        self.V_soma = None
        self.V_prox = None
        self.V_dist = None
        self.m_Na = None
        self.h_Na = None
        self.n_K = None
        self.m_Ca = None
        self.refrac_count = None
        self.Ca_dist_local = None
        self.bap_trace = None

        self.C_m = 1.0
        self.g_L_s = 0.1
        self.g_L_d = 0.1
        self.V_L = -60.0
        self.g_Na = 30.0
        self.V_Na = 60.0
        self.g_K = 15.0
        self.V_K = -75.0
        self.g_Ca = 10.0
        self.V_Ca = 80.0
        self.V_th = -50.0
        self.V_reset = -65.0
        self.refrac_time = 2.0

    def reset(self, batch_size: int):
        shape = (int(batch_size), self.n_neurons)
        self.V_soma = torch.ones(shape, device=self.device) * (-65.0)
        self.V_prox = torch.ones(shape, device=self.device) * (-65.0)
        self.V_dist = torch.ones(shape, device=self.device) * (-65.0)
        self.m_Na = torch.zeros(shape, device=self.device)
        self.h_Na = torch.ones(shape, device=self.device)
        self.n_K = torch.zeros(shape, device=self.device)
        self.m_Ca = torch.zeros(shape, device=self.device)
        self.refrac_count = torch.zeros(shape, device=self.device)
        self.Ca_dist_local = torch.zeros(shape, device=self.device)
        self.bap_trace = torch.zeros(shape, device=self.device)
        self.g_nmda_state = torch.zeros(shape, device=self.device)

    @staticmethod
    def _nmda_mg_block(v):
        return 1.0 / (1.0 + 0.28 * torch.exp(-0.062 * v))

    def forward(self, I_ext_soma, I_ext_prox, I_ext_dist, astro_modulation=None, nmda_drive=None, return_currents=False):
        if self.V_soma is None or self.V_soma.shape[0] != I_ext_soma.shape[0]:
            self.reset(I_ext_soma.shape[0])

        n_substeps = max(int(math.ceil(self.dt / max(self.max_sub_dt, 1e-6))), 1)
        sub_dt = self.dt / n_substeps

        if astro_modulation is None:
            astro_mod = torch.ones_like(self.V_soma)
        else:
            astro_mod = torch.clamp(astro_modulation, self.astro_clamp_min, self.astro_clamp_max)
        I_ext_dist_eff = I_ext_dist * astro_mod

        if nmda_drive is None:
            nmda_drive_eff = torch.sigmoid(I_ext_dist_eff)
        else:
            nmda_drive_eff = torch.clamp(nmda_drive, 0.0, 1.0)

        g_sp = torch.exp(self.log_g_sp).unsqueeze(0)
        g_pd = torch.exp(self.log_g_pd).unsqueeze(0)
        g_nmda_base = F.softplus(self.log_g_nmda).unsqueeze(0)
        bap_decay = math.exp(-sub_dt / max(self.tau_bap, 1e-6))
        I_NMDA_last = torch.zeros_like(self.V_dist)

        for _ in range(n_substeps):
            self.bap_trace = self.bap_trace * bap_decay
            self._update_gating_variables(sub_dt)

            I_Na = self.g_Na * (self.m_Na ** 3) * self.h_Na * (self.V_soma - self.V_Na)
            I_K = self.g_K * (self.n_K ** 4) * (self.V_soma - self.V_K)
            I_L_s = self.g_L_s * (self.V_soma - self.V_L)
            I_Ca = self.g_Ca * (self.m_Ca ** 2) * (self.V_dist - self.V_Ca)
            I_L_d = self.g_L_d * (self.V_dist - self.V_L)
            I_pd = g_pd * (self.V_prox - self.V_dist)
            I_sp = g_sp / self.p * (self.V_soma - self.V_prox)

            if self.use_nmda:
                dg = (-self.g_nmda_state / max(self.nmda_tau, 1e-6) + self.nmda_alpha * nmda_drive_eff)
                self.g_nmda_state = torch.clamp(self.g_nmda_state + dg * sub_dt, 0.0, 5.0)
                mg = self._nmda_mg_block(self.V_dist)
                I_NMDA = g_nmda_base * self.g_nmda_state * mg * (self.V_dist - self.E_exc)
            else:
                I_NMDA = torch.zeros_like(self.V_dist)
            I_NMDA_last = I_NMDA

            Ca_influx = self.alpha_Ca * F.relu(-I_Ca) + self.nmda_ca_coupling * F.relu(-I_NMDA)
            Ca_decay = (self.Ca_dist_local - self.Ca_rest) / self.tau_Ca_slow
            self.Ca_dist_local = torch.clamp(self.Ca_dist_local + (Ca_influx - Ca_decay) * sub_dt, 0.0, self.Ca_max)
            Ca_act = (self.Ca_dist_local ** 2) / (self.K_CAN ** 2 + self.Ca_dist_local ** 2 + 1e-8)
            I_CAN = self.g_CAN.unsqueeze(0) * Ca_act * (self.V_dist - self.E_CAN)

            I_bap_prox = self.g_bap_prox * self.bap_trace * (self.E_bap - self.V_prox)
            I_bap_dist = self.g_bap_dist * self.bap_trace * (self.E_bap - self.V_dist)

            dV_soma = (-(I_Na + I_K + I_L_s) - I_sp + I_ext_soma) / self.C_m
            dV_prox = (-(self.g_L_d * (self.V_prox - self.V_L)) + I_pd + I_sp * self.p + I_ext_prox + I_bap_prox) / self.C_m
            dV_dist = (-(I_Ca + I_L_d + I_CAN + I_NMDA) - I_pd + I_ext_dist_eff + I_bap_dist) / self.C_m

            self.V_soma = torch.clamp(self.V_soma + dV_soma * sub_dt, -100.0, 50.0)
            self.V_prox = torch.clamp(self.V_prox + dV_prox * sub_dt, -100.0, 50.0)
            self.V_dist = torch.clamp(self.V_dist + dV_dist * sub_dt, -100.0, 50.0)

        in_refrac = self.refrac_count > 0
        raw = self.V_soma - self.V_th
        raw = torch.where(in_refrac, torch.full_like(raw, -1e9), raw)
        spike = superspike_fn(raw)
        spike_hard = (raw > 0).float()

        self.V_soma = torch.where(spike_hard.bool(), torch.tensor(self.V_reset, device=self.device), self.V_soma)
        self.refrac_count = torch.where(
            spike_hard.bool(),
            torch.tensor(self.refrac_time, device=self.device),
            self.refrac_count - self.dt,
        )
        self.refrac_count = torch.clamp(self.refrac_count, min=0.0)
        self.bap_trace = torch.clamp(self.bap_trace + self.bap_amp * spike_hard, 0.0, 10.0)

        extra = {"I_NMDA_mean": I_NMDA_last.mean()} if return_currents else {}
        return spike, self.V_soma, self.V_prox, self.V_dist, extra

    def _update_gating_variables(self, dt: float):
        v_s = self.V_soma
        v_d = self.V_dist
        eps = 1e-8

        alpha_m = 0.1 * (v_s + 35.0) / (1.0 - torch.exp(-(v_s + 35.0) / 10.0) + eps)
        beta_m = 4.0 * torch.exp(-(v_s + 60.0) / 18.0)
        tau_m = 1.0 / (alpha_m + beta_m + eps)
        m_inf = alpha_m / (alpha_m + beta_m + eps)
        self.m_Na = torch.clamp(self.m_Na + (m_inf - self.m_Na) / tau_m * dt, 0.0, 1.0)

        alpha_h = 0.07 * torch.exp(-(v_s + 58.0) / 20.0)
        beta_h = 1.0 / (1.0 + torch.exp(-(v_s + 28.0) / 10.0))
        tau_h = 1.0 / (alpha_h + beta_h + eps)
        h_inf = alpha_h / (alpha_h + beta_h + eps)
        self.h_Na = torch.clamp(self.h_Na + (h_inf - self.h_Na) / tau_h * dt, 0.0, 1.0)

        alpha_n = 0.01 * (v_s + 34.0) / (1.0 - torch.exp(-(v_s + 34.0) / 10.0) + eps)
        beta_n = 0.125 * torch.exp(-(v_s + 44.0) / 80.0)
        tau_n = 1.0 / (alpha_n + beta_n + eps)
        n_inf = alpha_n / (alpha_n + beta_n + eps)
        self.n_K = torch.clamp(self.n_K + (n_inf - self.n_K) / tau_n * dt, 0.0, 1.0)

        m_ca_inf = 1.0 / (1.0 + torch.exp(-(v_d + 20.0) / 9.0))
        self.m_Ca = torch.clamp(self.m_Ca + (m_ca_inf - self.m_Ca) * dt, 0.0, 1.0)
