"""六级脉冲卷积与两级脉冲分类头。"""

import torch
from torch import nn

from config import Config
from neuron import ATPBudgetLIF


class SpikeOp(nn.Module):
    def __init__(self, op, cfg):
        super().__init__()
        self.op = op
        self.neuron = ATPBudgetLIF(cfg.neuron, cfg.variant)

    def forward(self, x):
        return self.neuron(self.op(x))


def aggregate(records):
    """正则项按层、时间等权平均；每样本代价与事件数跨层、跨时间累加。"""
    stats = {}
    for key in records[0]:
        values = torch.stack([record[key] for record in records])
        if key == "atp_min":
            stats[key] = values.amin()
        elif key in ("activity", "deficit", "atp_mean"):
            stats[key] = values.mean()
        else:
            stats[key] = values.sum()
    return stats


class ATPSpikingCNN(nn.Module):
    """静态输入为 BCHW；事件帧为 BTCHW，每次调用对应独立序列。"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        width = cfg.channels

        def conv_block(inputs):
            return nn.Sequential(
                nn.Conv2d(inputs, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
            )

        self.static_conv = conv_block(cfg.input_channels)
        self.n0 = ATPBudgetLIF(cfg.neuron, cfg.variant)
        for i in range(1, 6):
            setattr(self, f"conv{i}", SpikeOp(conv_block(width), cfg))
        self.pool1 = nn.MaxPool2d(2)
        self.pool2 = nn.MaxPool2d(2)
        self.drop1 = nn.Dropout(cfg.dropout)
        self.fc1 = SpikeOp(nn.Linear(width * 8 * 8, 2048, bias=False), cfg)
        self.fc2 = SpikeOp(nn.Linear(2048, cfg.classes * 10, bias=False), cfg)
        self.boost = nn.AvgPool1d(10, 10)

    def reset_state(self):
        for layer in self.modules():
            if isinstance(layer, ATPBudgetLIF):
                layer.reset_state()

    def _step(self, current):
        x, first = self.n0(current)
        records = [first]
        for i in range(1, 6):
            x, stats = getattr(self, f"conv{i}")(x)
            records.append(stats)
            if i == 2:
                x = self.pool1(x)
        x = self.drop1(self.pool2(x).flatten(1))
        x, hidden = self.fc1(x)
        x, output = self.fc2(x)
        scores = self.boost(x.unsqueeze(1)).squeeze(1)
        return scores, [*records, hidden, output]

    def forward(self, x):
        if x.ndim not in (4, 5) or x.shape[-3:] != (self.cfg.input_channels, 32, 32):
            raise ValueError("输入应为 [B,C,32,32] 或 [B,T,C,32,32]")
        if x.ndim == 5 and x.shape[1] != self.cfg.steps:
            raise ValueError("事件序列长度与配置的时间步数不一致")
        self.reset_state()
        try:
            static = self.static_conv(x) if x.ndim == 4 else None
            scores, records = [], []
            for t in range(self.cfg.steps):
                current = static if static is not None else self.static_conv(x[:, t])
                result, layer_stats = self._step(current)
                scores.append(result)
                records.extend(layer_stats)
            return torch.stack(scores).mean(0), aggregate(records)
        finally:
            self.reset_state()
