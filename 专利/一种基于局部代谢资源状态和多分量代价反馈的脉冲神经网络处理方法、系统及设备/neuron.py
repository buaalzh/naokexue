"""单舱室漏积分放电、活动代价与局部代谢反馈。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from config import ATPBudgetLIFConfig


class SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voltage):
        ctx.save_for_backward(voltage)
        return (voltage > 0).to(voltage.dtype)

    @staticmethod
    def backward(ctx, grad):
        (voltage,) = ctx.saved_tensors
        return grad / (1.0 + 5.0 * voltage.abs()).square()


class ATanSpike(torch.autograd.Function):
    """常规 LIF 对照的闭阈值与反正切替代梯度。"""

    @staticmethod
    def forward(ctx, voltage):
        ctx.save_for_backward(voltage)
        return (voltage >= 0).to(voltage.dtype)

    @staticmethod
    def backward(ctx, grad):
        (voltage,) = ctx.saved_tensors
        return grad / (1.0 + (torch.pi * voltage).square())


def activity_cost(x, candidate, v_after, cfg):
    """四个分量均为逐神经元相对代价，不表示硬件能耗。"""
    return {
        "spike": cfg.c_spike * candidate,
        "syn": cfg.c_syn * torch.tanh(x.abs() / cfg.syn_norm_scale),
        "nak": cfg.c_nak * candidate,
        "leak": cfg.c_leak * torch.tanh(v_after.abs()),
    }


class ATPBudgetLIF(nn.Module):
    """一次调用处理一个时间步。独立序列之间须调用 reset_state。"""

    def __init__(self, cfg=ATPBudgetLIFConfig(), variant="gated"):
        super().__init__()
        if variant not in ("lif", "plain", "gated"):
            raise ValueError("未知神经元类型")
        self.cfg = cfg
        self.variant = variant
        self.register_buffer("v", None, persistent=False)
        self.register_buffer("atp", None, persistent=False)

    def reset_state(self):
        self.v = self.atp = None

    def _apply(self, fn, recurse=True):
        self.reset_state()
        return super()._apply(fn, recurse=recurse)

    def forward(self, current: Tensor):
        if not current.is_floating_point() or current.ndim < 1 or not current.numel():
            raise ValueError("输入电流应为带批次维的非空浮点张量")
        # 低精度卷积后用单精度执行局部状态递推及代价归约。
        x = current.float() if current.dtype in (torch.float16, torch.bfloat16) else current
        cfg = self.cfg
        if (self.v is None or self.v.shape != x.shape or self.v.device != x.device
                or self.v.dtype != x.dtype):
            self.v = torch.zeros_like(x)
            if self.variant != "lif":
                self.atp = torch.full_like(x, cfg.atp_init)

        voltage = self.v + (x - (self.v - cfg.v_reset)) / cfg.tau_mem
        spike = ATanSpike if cfg.atan_surrogate else SurrogateSpike
        candidate = spike.apply(voltage - cfg.v_th)
        if cfg.hard_reset:
            self.v = torch.where(candidate.bool(), cfg.v_reset, voltage)
        else:
            self.v = voltage - candidate * cfg.v_th

        costs = activity_cost(x, candidate, self.v, cfg)
        total = costs["spike"] + costs["syn"] + costs["nak"] + costs["leak"]
        previous = self.atp
        output = candidate
        stats = {"activity": total.mean(), "deficit": x.new_zeros(())}
        if previous is not None:
            production = cfg.k_prod * (1.0 - previous)
            self.atp = (previous + (production - total) / cfg.tau_atp).clamp(
                cfg.atp_min, cfg.atp_max
            )
            stats["deficit"] = F.relu(cfg.atp_floor + cfg.deficit_margin - self.atp).mean()
            stats["atp_mean"] = self.atp.detach().mean()
            stats["atp_min"] = self.atp.detach().amin()
            if self.variant == "gated":
                # 只截断调节分支；亏空损失仍沿时间维回传。
                source = previous.detach() if cfg.detach_atp_in_gate else previous
                gate = torch.sigmoid(cfg.atp_slope * (source - cfg.atp_mid))
                output = candidate * gate

        with torch.no_grad():
            batch = x.shape[0]
            stats.update({k: value.sum() / batch for k, value in costs.items()})
            stats["compute"] = stats["spike"] + stats["leak"]
            stats["total_cost"] = total.sum() / batch
            stats["candidates"] = candidate.sum() / batch
            stats["output_count"] = torch.count_nonzero(output) / batch
            stats["modulated_count"] = torch.count_nonzero(output != candidate) / batch
            stats["output_mass"] = output.sum() / batch
            stats["neurons"] = x.new_tensor(x.numel() // batch)
        return output, stats
