import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .surrogate import superspike_fn


class SingleCompartmentNeuron(nn.Module):
    """
    单舱室脉冲神经元（LIF），同时接收快、慢两条通路的电流输入。
    接口保持与三舱室版本兼容，忽略不使用的参数（如 nmda, astro 等）。
    """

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
        # 单舱室专有参数
        tau_m: float = 5.0,
        v_th: float = 2.5,
        v_reset: float = 0.0,
    ):
        super().__init__()
        self.n_neurons = int(n_neurons)
        self.dt = float(dt)
        self.device = device
        self.tau_m = float(tau_m)
        self.v_th = float(v_th)
        self.v_reset = float(v_reset)

        # 状态变量
        self.V = None

    def reset(self, batch_size: int):
        shape = (int(batch_size), self.n_neurons)
        self.V = torch.zeros(shape, device=self.device)

    def forward(
        self,
        I_ext_soma,      # 快通路 + 递归输入
        I_ext_prox,      # 未使用，保留接口
        I_ext_dist,      # 慢通路输入
        astro_modulation=None,
        nmda_drive=None,
        return_currents=False,
    ):
        if self.V is None or self.V.shape[0] != I_ext_soma.shape[0]:
            self.reset(I_ext_soma.shape[0])

        # 同时整合快、慢输入（忽略 prox 和 nmda_drive）
        I_total = I_ext_soma + I_ext_dist

        # LIF 动力学（欧拉积分）
        dV = (-self.V + I_total) / self.tau_m * self.dt
        self.V = self.V + dV

        # 发放与重置
        raw = self.V - self.v_th
        spike = superspike_fn(raw)               # 代理梯度
        spike_hard = (raw > 0).float()           # 前向硬脉冲
        self.V = self.V * (1 - spike_hard) + self.v_reset * spike_hard  # 减去阈值（重置）

        extra = {}
        if return_currents:
            # 保持与旧代码兼容，提供 I_NMDA_mean 键
            extra["I_NMDA_mean"] = I_total.mean().detach()

        # 返回形式与原三舱室一致（后三个 V 仅占位）
        return spike, self.V, self.V, self.V, extra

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
