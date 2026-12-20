"""Fixed-window MCM-SNN and temporal ablations. Input shape: T, B, 2, H, W."""
from math import log, pi
import torch
from torch import nn
from torch.nn import functional as F


class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        a = ctx.alpha
        return grad * (a / 2) / (1 + (pi * a * x / 2).square()), None


def inhibit(x):
    pos, neg = F.max_pool2d(x, 2, ceil_mode=True).unbind(1)
    delta = pos - neg
    return torch.stack((delta.relu(), (-delta).relu()), dim=1)


def statistics(x, previous):
    diff = (x - previous).abs()
    return torch.stack(
        (
            x.mean(-1),
            x.std(-1, unbiased=False),
            diff.mean(-1),
            diff.std(-1, unbiased=False),
            (x.abs() > 0.01).to(x.dtype).mean(-1),
        ),
        dim=-1,
    )


class Integrator(nn.Module):
    def __init__(self, tau, *, learnable=True):
        super().__init__()
        gamma = torch.full_like(tau, 0.5)
        if learnable:
            self.log_tau = nn.Parameter(tau.log())
            self.gamma = nn.Parameter(gamma)
        else:
            self.register_buffer("log_tau", tau.log())
            self.register_buffer("gamma", gamma)

    def forward(self, state, x):
        tau = self.log_tau.clamp(log(0.5), log(200.0)).exp()
        return state * torch.exp(-1 / tau) + self.gamma * x


class MCMSNN(nn.Module):
    def __init__(
        self,
        classes=11,
        variant="mcm",
        threshold=1.0,
        soma_threshold=1.0,
        alpha=2.0,
        bn_scale=1.0,
    ):
        super().__init__()
        if classes < 2 or min(threshold, soma_threshold, alpha, bn_scale) <= 0:
            raise ValueError("Invalid class count or neuron parameters")
        self.threshold = threshold
        self.soma_threshold = soma_threshold
        self.alpha = alpha
        layers = []
        for a, b in ((2, 64), (64, 128), (128, 128)):
            bn = nn.BatchNorm2d(b)
            nn.init.constant_(bn.weight, bn_scale * threshold)
            layers.extend(
                (
                    nn.Conv2d(a, b, 3, padding=1, bias=False),
                    bn,
                    nn.ReLU(),
                    nn.AvgPool2d(2, ceil_mode=True, count_include_pad=False),
                )
            )
        self.front = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        # Initialize all shared layers before any variant-specific random draws.
        self.project = nn.Sequential(
            nn.Linear(128, 256, bias=False), nn.LayerNorm(256), nn.ReLU()
        )
        self.dropout = nn.Dropout(0.3)
        self.readout = nn.Linear(256, classes)
        nn.init.xavier_normal_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.variant = variant
        if variant == "mcm":
            self.branches = Integrator(torch.tensor([2.0, 5.0, 12.0]).repeat(128, 1))
            with torch.no_grad():
                self.branches.log_tau.add_(
                    torch.randn_like(self.branches.log_tau) * 0.05
                )
            self.context = nn.Linear(5, 16, bias=False)
            # Eq. (4): use the stated auxiliary constants; learn Win, Wg and bg.
            self.mod = Integrator(torch.full((16,), 10.0), learnable=False)
            self.gain = nn.Linear(16, 3)
            nn.init.zeros_(self.gain.weight)
            nn.init.zeros_(self.gain.bias)
        elif variant == "lif":
            # A single shared decay on projected currents, without dendrites.
            self.single = Integrator(torch.tensor(5.0))
        elif variant != "avg":
            raise ValueError(variant)

    @staticmethod
    def check(frames):
        if (
            frames.ndim != 5
            or frames.shape[2] != 2
            or min(frames.shape) < 1
            or min(frames.shape[-2:]) < 16
        ):
            raise ValueError("Expected [T,B,2,H,W] with H,W >= 16")

    def forward(self, frames):
        self.check(frames)
        steps, batch = frames.shape[:2]
        x = self.front(inhibit(frames.flatten(0, 1))).reshape(steps, batch, 128)
        if self.variant == "avg":
            pooled = self.project(x.mean(0))
            return self.readout(self.dropout(pooled)), None
        u = x.new_zeros(batch, 256)
        count = torch.zeros_like(u)
        voltages = []
        if self.variant == "lif":
            for f in x:
                u = self.single(u, self.project(f))
                spike = Spike.apply(u - self.threshold, self.alpha)
                u = u - spike * self.threshold
                count = count + spike
                voltages.append(u)
        else:
            v = x.new_zeros(batch, 128, 3)
            mod = x.new_zeros(batch, 16)
            prev = torch.cat((x[:1], x[:-1]), 0)
            drive = self.context(statistics(x, prev))
            fused = []
            for f, z in zip(x, drive):
                v = self.branches(v, f.unsqueeze(-1))
                v = v - self.threshold * Spike.apply(v - self.threshold, self.alpha)
                mod = self.mod(mod, z)
                gains = 1 + 0.3 * self.gain(mod).tanh()
                fused.append((v * gains.unsqueeze(1)).sum(-1))
            for current in self.project(torch.stack(fused)):
                u = u + current
                spike = Spike.apply(u - self.soma_threshold, self.alpha)
                u = u - self.soma_threshold * spike
                count = count + spike
                voltages.append(u)
        return self.readout(self.dropout(count / steps)), torch.stack(voltages)


def objective(result, labels, weight):
    logits, voltages = result
    loss = F.cross_entropy(logits, labels)
    if voltages is not None:
        loss = loss + weight * voltages.var(dim=0, unbiased=False).mean()
    return loss


def optimizer(model, lr=5e-4):
    groups = [[], [], []]
    for name, p in model.named_parameters():
        if name.endswith((".log_tau", ".gamma")):
            groups[1].append(p)
        elif name.startswith(("context.", "gain.")):
            groups[2].append(p)
        else:
            groups[0].append(p)
    return torch.optim.AdamW(
        [
            dict(params=groups[0], lr=lr, weight_decay=5e-4),
            dict(params=groups[1], lr=0.3 * lr, weight_decay=0.0),
            dict(params=groups[2], lr=0.3 * lr, weight_decay=1e-4),
        ]
    )
