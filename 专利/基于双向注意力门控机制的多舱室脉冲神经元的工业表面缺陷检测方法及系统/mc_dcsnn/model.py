import torch
from torch import nn
from spikingjelly.activation_based import base, functional, layer, neuron, surrogate

from .config import ModelConfig


class MultiCompartmentNode(base.MemoryModule):
    """Independent dendritic integration with apical gain and a hard-reset soma."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.step_mode = "m"
        self.tau_basal = config.tau_basal
        self.tau_apical = config.tau_apical
        self.tau_soma = config.tau_soma
        self.threshold = config.threshold
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.surrogate_function = surrogate.Sigmoid(alpha=1.0)
        for name in ("v_basal", "v_apical", "v_soma"):
            self.register_memory(name, 0.0)

    def multi_step_forward(self, basal, apical):
        if basal.shape != apical.shape or basal.ndim < 2 or basal.shape[0] < 1:
            raise ValueError("Dendritic inputs must have matching nonempty [T, B, ...] shapes")
        if not basal.is_floating_point() or basal.dtype != apical.dtype or basal.device != apical.device:
            raise ValueError("Dendritic inputs must share a floating dtype and device")
        if isinstance(self.v_basal, float):
            self.v_basal = torch.zeros_like(basal[0])
            self.v_apical = torch.zeros_like(apical[0])
            self.v_soma = torch.zeros_like(basal[0])
        elif self.v_basal.shape != basal[0].shape:
            raise ValueError("Reset the neuron before changing its batch or spatial dimensions")

        spikes = []
        for basal_current, apical_current in zip(basal, apical):
            self.v_basal = self.v_basal * (1.0 - 1.0 / self.tau_basal) + basal_current
            self.v_apical = self.v_apical * (1.0 - 1.0 / self.tau_apical) + apical_current
            gain = 2.0 * torch.sigmoid(self.alpha * self.v_apical)
            self.v_soma = self.v_soma * (1.0 - 1.0 / self.tau_soma) + self.v_basal * gain
            spike = self.surrogate_function(self.v_soma - self.threshold)
            self.v_soma = self.v_soma * (1.0 - spike.detach())
            spikes.append(spike)
        return torch.stack(spikes)


def _lif(config, step_mode):
    return neuron.LIFNode(
        tau=float(config.tau_lif), decay_input=False, v_threshold=1.0, v_reset=0.0,
        surrogate_function=surrogate.Sigmoid(alpha=1.0), detach_reset=True,
        step_mode=step_mode, backend="torch",
    )


class StaticEncoder(nn.Module):
    """Encode once and reuse the same binary feature map over the time window."""

    def __init__(self, config):
        super().__init__()
        self.time_steps = config.time_steps
        self.features = nn.Sequential(
            nn.Conv2d(1, config.initial_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(config.initial_channels), nn.MaxPool2d(2),
        )
        self.lif = _lif(config, "s")

    def forward(self, image):
        spike = self.lif(self.features(image))
        return spike.unsqueeze(0).expand(self.time_steps, *spike.shape)


class DenseBlock(nn.Module):
    def __init__(self, in_channels, config):
        super().__init__()
        self.basal_path = nn.Sequential(
            layer.Conv2d(in_channels, config.growth_rate, 3, padding=1, bias=False, step_mode="m"),
            layer.BatchNorm2d(config.growth_rate, step_mode="m"),
        )
        self.apical_path = nn.Sequential(
            layer.Conv2d(in_channels, config.growth_rate, 1, bias=False, step_mode="m"),
            layer.BatchNorm2d(config.growth_rate, step_mode="m"),
        )
        self.node = MultiCompartmentNode(config)

    def forward(self, spikes):
        output = self.node(self.basal_path(spikes), self.apical_path(spikes))
        return torch.cat((spikes, output), dim=2)


class MCDCSNN(nn.Module):
    """Image batches in [B, 1, H, W], output spikes in [T, B, classes]."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = StaticEncoder(config)
        self.dense_layers = nn.ModuleList(
            DenseBlock(config.initial_channels + index * config.growth_rate, config)
            for index in range(config.dense_blocks)
        )
        channels = config.initial_channels + config.dense_blocks * config.growth_rate
        reduced_channels = max(1, channels // 2)
        self.transition = nn.Sequential(
            layer.BatchNorm2d(channels, step_mode="m"), _lif(config, "m"),
            layer.Conv2d(channels, reduced_channels, 1, bias=False, step_mode="m"),
            layer.AvgPool2d(2, step_mode="m"),
        )
        self.classifier = nn.Sequential(
            layer.AdaptiveAvgPool2d((1, 1), step_mode="m"), layer.Flatten(step_mode="m"),
            layer.Dropout(config.dropout, step_mode="m"),
            layer.Linear(reduced_channels, config.num_classes, step_mode="m"), _lif(config, "m"),
        )

    def reset(self):
        functional.reset_net(self.encoder)
        functional.reset_net(self.dense_layers)
        functional.reset_net(self.transition)
        functional.reset_net(self.classifier)

    def forward(self, image):
        if image.ndim != 4 or image.shape[0] < 1 or image.shape[1] != 1 or min(image.shape[2:]) < 4:
            raise ValueError("Expected nonempty grayscale images [B, 1, H, W] with H, W >= 4")
        # Each image batch is an independent simulation; state must not cross batches.
        self.reset()
        try:
            spikes = self.encoder(image)
            for block in self.dense_layers:
                spikes = block(spikes)
            return self.classifier(self.transition(spikes))
        finally:
            self.reset()

    def firing_rates(self, image):
        return self(image).mean(dim=0)
