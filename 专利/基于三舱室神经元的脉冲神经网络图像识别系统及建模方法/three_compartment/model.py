import math

import torch
from torch import nn

from .config import ModelConfig
from .neuron import ThreeCompartmentNeuron
from .surrogate import sigmoid_spike


class ConvFeatureStem(nn.Module):
    def __init__(self, config):
        super().__init__()
        layers = []
        source = config.in_channels
        for index, channels in enumerate((64, 64, 128, 128, 256, 256, 384)):
            layers.extend((nn.Conv2d(source, channels, 3, padding=1, bias=False),
                           nn.BatchNorm2d(channels), nn.GELU()))
            if index in (1, 3, 5):
                layers.append(nn.MaxPool2d(2))
            source = channels
        layers.append(nn.AdaptiveAvgPool2d(1))
        self.features = nn.Sequential(*layers)
        self.projection = nn.Sequential(
            nn.Flatten(), nn.Linear(384, 512, bias=False), nn.BatchNorm1d(512),
            nn.GELU(), nn.Dropout(config.dropout), nn.Linear(512, config.feature_dim),
            nn.GELU(), nn.Dropout(config.dropout),
        )

    def forward(self, images):
        return self.projection(self.features(images))


class DualPathEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.fast_head = nn.Linear(config.feature_dim, config.feature_dim)
        self.slow_head = nn.Linear(config.feature_dim, config.feature_dim)

    def probabilities(self, features):
        cfg = self.config
        return (torch.sigmoid(cfg.fast_scale * self.fast_head(features) - cfg.fast_bias),
                torch.sigmoid(cfg.slow_scale * self.slow_head(features) - cfg.slow_bias))

    def forward(self, fast_probability, slow_probability, memory):
        threshold = (torch.rand_like(fast_probability) if self.training
                     else torch.full_like(fast_probability, self.config.eval_threshold))
        fast = sigmoid_spike(fast_probability - threshold, self.config.sigmoid_beta)
        memory = memory + self.config.slow_alpha * (slow_probability - memory)
        return fast, memory


class HybridReadout(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.projection = nn.Linear(config.hidden_dim, config.num_classes, bias=False)
        eta = config.initial_spike_weight
        self.mix_logit = nn.Parameter(torch.tensor(math.log(eta / (1 - eta))))
        # N is unspecified in the document; normalize classes within each image.
        self.voltage_normalization = nn.LayerNorm(config.num_classes)

    @property
    def spike_weight(self):
        return torch.sigmoid(self.mix_logit).clamp(1e-4, 1 - 1e-4)

    def step(self, hidden_spike, voltage):
        cfg = self.config
        voltage = voltage + cfg.dt * (-voltage + self.projection(hidden_spike)) / cfg.tau_output
        pre_reset_voltage = voltage
        spike = sigmoid_spike(voltage - cfg.output_threshold, cfg.sigmoid_beta)
        voltage = voltage - cfg.output_threshold * spike
        return spike, pre_reset_voltage, voltage

    def fuse(self, voltage_mean, spike_rate):
        weight = self.spike_weight
        normalized = self.voltage_normalization(voltage_mean)
        return weight * spike_rate + (1 - weight) * normalized


class ThreeCompartmentClassifier(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.stem = ConvFeatureStem(config)
        self.encoder = DualPathEncoder(config)
        self.fast_input = nn.Linear(config.feature_dim, config.hidden_dim, bias=False)
        self.slow_input = nn.Linear(config.feature_dim, config.hidden_dim, bias=False)
        self.recurrent = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.proximal_recurrent = (nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
                                   if config.proximal_recurrence else None)
        self.neuron = ThreeCompartmentNeuron(config)
        self.readout = HybridReadout(config)
        for layer in (self.fast_input, self.slow_input, self.recurrent, self.readout.projection):
            nn.init.xavier_uniform_(layer.weight)
        with torch.no_grad():
            self.recurrent.weight.mul_(0.25)

    def forward(self, images, return_trace=False):
        cfg = self.config
        if images.ndim != 4 or images.shape[1] != cfg.in_channels or min(images.shape[-2:]) < 8:
            raise ValueError("Expected NCHW images with configured channels and size >= 8")
        features = self.stem(images)
        fast_probability, slow_probability = self.encoder.probabilities(features)
        memory = torch.zeros_like(slow_probability)
        last_spike = images.new_zeros((images.shape[0], cfg.hidden_dim))
        state = self.neuron.initial_state(last_spike)
        voltage = images.new_zeros((images.shape[0], cfg.num_classes))
        voltage_sum, spike_sum = torch.zeros_like(voltage), torch.zeros_like(voltage)
        hidden_sum = torch.zeros_like(last_spike)
        fast_sum = torch.zeros_like(fast_probability)
        nmda_sum = images.new_zeros(())
        trace = []
        for _ in range(cfg.steps):
            fast, memory = self.encoder(fast_probability, slow_probability, memory)
            current_soma = self.fast_input(fast) + self.recurrent(last_spike)
            current_distal = self.slow_input(memory)
            current_proximal = (self.proximal_recurrent(last_spike) if self.proximal_recurrent is not None
                                else torch.zeros_like(current_soma))
            last_spike, state, nmda = self.neuron(current_soma, current_proximal, current_distal, state)
            output_spike, pre_reset_voltage, voltage = self.readout.step(last_spike, voltage)
            voltage_sum = voltage_sum + pre_reset_voltage
            spike_sum = spike_sum + output_spike
            hidden_sum = hidden_sum + last_spike
            fast_sum = fast_sum + fast
            nmda_sum = nmda_sum + nmda.mean().detach()
            if return_trace:
                trace.append({"soma": state.soma.detach(), "proximal": state.proximal.detach(),
                              "distal": state.distal.detach(), "bap": state.bap.detach(),
                              "hidden_spike": last_spike.detach(), "memory": memory.detach()})
        voltage_mean, spike_rate = voltage_sum / cfg.steps, spike_sum / cfg.steps
        scores = self.readout.fuse(voltage_mean, spike_rate)
        aux = {"hidden_rate": hidden_sum / cfg.steps, "fast_rate": fast_sum / cfg.steps,
               "output_rate": spike_rate, "voltage_mean": voltage_mean,
               "nmda_mean": nmda_sum / cfg.steps, "spike_weight": self.readout.spike_weight.detach()}
        if return_trace:
            aux["trace"] = trace
        return scores, aux
