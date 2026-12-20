"""Multi-timescale spiking network. Input: [T, B, 2, H, W], ON then OFF."""
from dataclasses import dataclass
from math import exp, log, pi
from typing import NamedTuple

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
    pos, neg = F.avg_pool2d(x, 2, ceil_mode=True, count_include_pad=False).unbind(1)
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
            (x > 1e-6).to(x.dtype).mean(-1),
        ),
        dim=-1,
    )


class Integrator(nn.Module):
    def __init__(self, tau):
        super().__init__()
        self.log_tau = nn.Parameter(tau.log())
        self.gamma = nn.Parameter(torch.full_like(tau, 0.5))

    def forward(self, state, x):
        tau = self.log_tau.clamp(log(0.5), log(200.0)).exp()
        return state * torch.exp(-1 / tau) + self.gamma * x


class State(NamedTuple):
    previous: torch.Tensor
    dendrites: torch.Tensor
    modulation: torch.Tensor
    soma: torch.Tensor
    count: torch.Tensor


@dataclass(frozen=True)
class ExitRule:
    minimum: int = 3
    threshold: float = 3.0
    tau: float = 4.0

    def __post_init__(self):
        if self.minimum < 1 or not self.tau > 0 or not self.threshold >= 0:
            raise ValueError("Invalid exit parameters")

    def update(self, logits, last, evidence, step):
        values, indices = logits.softmax(-1).topk(2)
        label = indices[:, 0]
        margin = values[:, 0] - values[:, 1]
        evidence = torch.where(
            label == last, evidence * exp(-1 / self.tau) + margin, margin
        )
        return label, evidence, (step >= self.minimum) & (evidence > self.threshold)


class MCSNN(nn.Module):
    def __init__(
        self, classes=11, threshold=1.0, soma_threshold=1.0, alpha=2.0, bn_scale=1.0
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
        self.branches = Integrator(torch.tensor([2.0, 8.0, 32.0]).repeat(128, 1))
        self.context = nn.Linear(5, 16)
        self.mod = Integrator(torch.full((16,), 10.0))
        self.gain = nn.Linear(16, 3)
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)
        self.project = nn.Sequential(nn.Linear(128, 256), nn.LayerNorm(256), nn.ReLU())
        self.voltage_norm = nn.LayerNorm(256, elementwise_affine=False)
        self.aux = nn.Linear(256, classes)
        self.dropout = nn.Dropout(0.3)
        self.readout = nn.Linear(256, classes)
        nn.init.xavier_normal_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def step(self, x, state):
        if state is None:
            state = State(
                x,
                x.new_zeros(len(x), 128, 3),
                x.new_zeros(len(x), 16),
                x.new_zeros(len(x), 256),
                x.new_zeros(len(x), 256),
            )
        v = self.branches(state.dendrites, x.unsqueeze(-1))
        v = v - self.threshold * Spike.apply(v - self.threshold, self.alpha)
        mod = self.mod(state.modulation, self.context(statistics(x, state.previous)))
        gain = 1 + 0.3 * self.gain(mod).tanh()
        fused = (gain.unsqueeze(1) * v).sum(-1)
        soma = state.soma + self.project(fused)
        fired = Spike.apply(soma - self.soma_threshold, self.alpha)
        soma = soma - self.soma_threshold * fired
        # Keep the physical reset state separate from the normalized readout.
        aux = self.aux(self.voltage_norm(soma))
        return State(x, v, mod, soma, state.count + fired), aux, gain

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
        features = self.front(inhibit(frames.flatten(0, 1))).reshape(steps, batch, 128)
        state = None
        aux, volts, gains = [], [], []
        for x in features:
            state, logits, gain = self.step(x, state)
            aux.append(logits)
            volts.append(state.soma)
            gains.append(gain)
        return (
            self.readout(self.dropout(state.count / steps)),
            torch.stack(aux),
            torch.stack(volts),
            torch.stack(gains),
        )

    @torch.inference_mode()
    def predict(self, frames, rule=ExitRule()):
        """Process only unfinished sequences, including the convolutional front end."""
        if self.training:
            raise RuntimeError("Call eval() before adaptive inference")
        self.check(frames)
        steps, batch = frames.shape[:2]
        active = torch.arange(batch, device=frames.device)
        last = torch.full_like(active, -1)
        evidence = frames.new_zeros(batch)
        output = frames.new_empty(batch, self.readout.out_features)
        lengths = torch.empty_like(active)
        state = None
        for t in range(1, steps + 1):
            x = self.front(inhibit(frames[t - 1].index_select(0, active)))
            state, aux, _ = self.step(x, state)
            last, evidence, done = rule.update(aux, last, evidence, t)
            if t == steps:
                done = torch.ones_like(done)
            finished = active[done]
            if finished.numel():
                output[finished] = self.readout(state.count[done] / t)
                lengths[finished] = t
            keep = ~done
            active = active[keep]
            if not active.numel():
                break
            state = State(*(v[keep] for v in state))
            last, evidence = last[keep], evidence[keep]
        return output, lengths
