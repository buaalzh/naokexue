import math

import pytest
import torch
from torch import nn

from three_compartment import ModelConfig, ThreeCompartmentClassifier
from three_compartment.model import DualPathEncoder, HybridReadout
from three_compartment.neuron import ThreeCompartmentNeuron
from three_compartment.surrogate import sigmoid_spike, superspike


@pytest.fixture(autouse=True)
def reproducible():
    torch.manual_seed(42)
    torch.set_num_threads(2)


def test_analytic_surrogate_derivatives():
    voltage = torch.tensor([-1.0, 0.0, 0.5], requires_grad=True)
    spikes = sigmoid_spike(voltage, 3.0)
    assert spikes.tolist() == [0, 0, 1]
    spikes.sum().backward()
    p = torch.sigmoid(3 * voltage.detach())
    torch.testing.assert_close(voltage.grad, 3 * p * (1 - p))
    voltage.grad = None
    superspike(voltage, 2.0, 0.7).sum().backward()
    torch.testing.assert_close(voltage.grad, 0.7 / (1 + 2 * voltage.detach().abs()).square())


def test_dual_path_closed_form_and_encoder_gradient():
    cfg = ModelConfig(feature_dim=4, hidden_dim=3)
    encoder = DualPathEncoder(cfg).eval()
    p = torch.tensor([[0.2, 0.8, 0.5, 0.7]], requires_grad=True)
    slow = torch.ones_like(p) * 0.3
    memory = torch.zeros_like(p)
    for _ in range(6):
        fast, memory = encoder(p, slow, memory)
    assert fast.tolist() == [[0, 1, 0, 1]]
    torch.testing.assert_close(memory, slow * (1 - (1 - cfg.slow_alpha) ** 6))
    fast.sum().backward()
    assert torch.all(p.grad > 0)


def test_literal_patent_coupling_and_independent_capacitances():
    cfg = ModelConfig(hidden_dim=1, soma_area_ratio=0.5)
    neuron = ThreeCompartmentNeuron(cfg)
    state = neuron.initial_state(torch.zeros(1, 1))
    state.soma.fill_(-60)
    state.proximal.fill_(-65)
    state.distal.fill_(-70)
    soma, prox, dist = neuron.coupling_currents(state)
    torch.testing.assert_close(soma, torch.tensor([[2.0]]))
    torch.testing.assert_close(prox, torch.tensor([[2.0]]))
    torch.testing.assert_close(dist, torch.tensor([[1.0]]))


def test_single_euler_step_matches_printed_equations():
    cfg = ModelConfig(hidden_dim=1, dt=0.1, max_sub_dt=0.1,
                      capacitance_soma=2, capacitance_proximal=3, capacitance_distal=4)
    neuron = ThreeCompartmentNeuron(cfg).double()
    state = neuron.initial_state(torch.zeros(1, 1, dtype=torch.double))
    state.soma.fill_(-60)
    state.proximal.fill_(-62)
    state.distal.fill_(-64)
    _, result, _ = neuron(torch.tensor([[1.0]], dtype=torch.double),
                          torch.tensor([[-2.0]], dtype=torch.double),
                          torch.tensor([[3.0]], dtype=torch.double), state)
    # Independently compute the initial gate update, ionic currents and Euler increment.
    am = 0.1 * (-60 + 35) / (1 - math.exp(-(-60 + 35) / 10))
    ah = 0.07 * math.exp(-(-60 + 58) / 20)
    bh = 1 / (1 + math.exp(-(-60 + 28) / 10))
    an = 0.01 * (-60 + 34) / (1 - math.exp(-(-60 + 34) / 10))
    m, h, n = 0.1 * am, 1 - 0.1 * bh, 0.1 * an
    mc = 0.1 / (1 + math.exp(-(-64 + 20) / 9))
    i_na, i_k = 30 * m ** 3 * h * (-120), 15 * n ** 4 * 15
    i_ca = 10 * mc ** 2 * (-144)
    nmda = 0.1 * 0.2 / (1 + math.exp(-3))
    i_nmda = 0.35 * nmda / (1 + 0.28 * math.exp(0.062 * 64)) * (-64)
    ca = 0.1 * (5e-6 * max(-i_ca, 0) + 3e-6 * max(-i_nmda, 0) + 0.05 / 1000)
    i_can = 0.3 * ca ** 2 / (0.09 + ca ** 2 + 1e-8) * (-64)
    expected = [-60 + 0.1 * (-i_na - i_k + 0.8 + 1) / 2,
                -62 + 0.1 * (0.2 + 0.4 + 0.4 - 2) / 3,
                -64 + 0.1 * (-i_ca - i_can - i_nmda + 0.4 + 0.4 + 3) / 4]
    for actual, value in zip((result.soma, result.proximal, result.distal), expected):
        torch.testing.assert_close(actual, torch.tensor([[value]], dtype=torch.double))


def test_bap_refractory_and_hard_reset():
    cfg = ModelConfig(hidden_dim=1, dt=0.25, max_sub_dt=0.25)
    neuron = ThreeCompartmentNeuron(cfg)
    zero = torch.zeros(1, 1)
    state = neuron.initial_state(zero)
    state.bap.fill_(2)
    spike, state, _ = neuron(zero + 1000, zero, zero, state)
    assert spike.item() == 1
    assert state.soma.item() == -65
    torch.testing.assert_close(state.bap, zero + 2 * math.exp(-cfg.dt / cfg.tau_bap) + 1)
    assert state.refractory.item() == cfg.refractory_ms
    spike, state, _ = neuron(zero + 1000, zero, zero, state)
    assert spike.item() == 0


def test_gate_rate_singularities_have_finite_gradient():
    x = torch.tensor([0.0, 1e-8, -1e-8, -5.0], requires_grad=True)
    values = ThreeCompartmentNeuron._vtrap(x, 10)
    assert values[0].item() == 10
    values.sum().backward()
    assert torch.isfinite(x.grad).all()
    torch.testing.assert_close(x.grad[0], torch.tensor(0.5))


def test_hybrid_formula_and_output_threshold_reset():
    readout = HybridReadout(ModelConfig(hidden_dim=4, num_classes=3))
    voltage = torch.tensor([[1.0, 2.0, -1.0]])
    rate = torch.tensor([[0.0, 0.5, 1.0]])
    normalized = (voltage - voltage.mean(1, keepdim=True)) / torch.sqrt(voltage.var(1, unbiased=False, keepdim=True) + 1e-5)
    scores = readout.fuse(voltage, rate)
    torch.testing.assert_close(scores, 0.1 * rate + 0.9 * normalized)
    scores[0, 1].backward()
    assert readout.mix_logit.grad.abs() > 0
    with torch.no_grad():
        readout.projection.weight.fill_(12)
    spikes, before, after = readout.step(torch.ones(1, 4), torch.zeros(1, 3))
    assert torch.all(spikes == 1)
    torch.testing.assert_close(after, before - readout.config.output_threshold)


@pytest.mark.parametrize("channels", [1, 3])
def test_architecture_state_isolation_and_end_to_end_gradients(channels):
    cfg = ModelConfig(in_channels=channels, feature_dim=32, hidden_dim=64, num_classes=3)
    model = ThreeCompartmentClassifier(cfg)
    convolutions = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    assert len(convolutions) == 7
    assert all(m.kernel_size == (3, 3) and m.padding == (1, 1) and m.stride == (1, 1) for m in convolutions)
    images = torch.rand(4, channels, 32, 32)
    scores, aux = model(images)
    torch.nn.functional.cross_entropy(scores, torch.tensor([0, 1, 2, 0])).backward()
    for parameter in (model.stem.features[0].weight, model.encoder.fast_head.weight,
                      model.encoder.slow_head.weight, model.fast_input.weight, model.slow_input.weight,
                      model.neuron.log_g_sp, model.neuron.log_g_pd, model.neuron.log_g_can,
                      model.neuron.log_g_nmda, model.readout.mix_logit, model.readout.projection.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().max() > 0
    assert aux["hidden_rate"].min() >= 0 and aux["hidden_rate"].max() <= 1
    model.eval()
    with torch.no_grad():
        first, _ = model(images[:1])
        model(images[1:])
        second, _ = model(images[:1])
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_optional_local_excitatory_inhibitory_input():
    model = ThreeCompartmentClassifier(ModelConfig(feature_dim=16, hidden_dim=16, proximal_recurrence=True))
    assert model.proximal_recurrent.weight.min() < 0 < model.proximal_recurrent.weight.max()
    scores, _ = model(torch.rand(3, 3, 16, 16))
    scores[:, 1].sum().backward()
    assert model.proximal_recurrent.weight.grad is not None
