import unittest

import torch
from spikingjelly.activation_based import surrogate

from mc_dcsnn import MCDCSNN, ModelConfig, MultiCompartmentNode


class NeuronTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_dynamics_match_explicit_recurrence(self):
        config = ModelConfig(2, tau_basal=2.0, tau_apical=3.0, tau_soma=4.0, threshold=1.5)
        node = MultiCompartmentNode(config)
        basal = torch.tensor([[0.4, 0.9], [0.7, 0.1], [-0.1, 1.1], [0.9, 0.4]])
        apical = torch.tensor([[-2.0, 2.0], [-1.0, 0.2], [2.0, -3.0], [0.5, 1.0]])
        vb, va, vs = torch.zeros(2), torch.zeros(2), torch.zeros(2)
        expected = []
        for b, a in zip(basal, apical):
            vb = vb * 0.5 + b
            va = va * (2 / 3) + a
            vs = vs * 0.75 + vb * (2 * torch.sigmoid(va))
            spike = (vs >= config.threshold).float()
            vs = vs * (1 - spike)
            expected.append(spike)
        actual = node(basal, apical)
        torch.testing.assert_close(actual, torch.stack(expected))
        torch.testing.assert_close(node.v_basal, vb)
        torch.testing.assert_close(node.v_apical, va)
        torch.testing.assert_close(node.v_soma, vs)

    def test_gain_amplifies_and_suppresses(self):
        node = MultiCompartmentNode(ModelConfig(2))
        spikes = node(torch.ones(1, 3), torch.tensor([[-5.0, 0.0, 5.0]]))
        self.assertEqual(spikes.tolist(), [[0.0, 0.0, 1.0]])
        self.assertLess(node.v_soma[0].item(), 0.02)
        self.assertEqual(node.v_soma[1].item(), 1.0)
        self.assertEqual(node.v_soma[2].item(), 0.0)
        torch.testing.assert_close(node.v_basal, torch.ones(3))
        torch.testing.assert_close(node.v_apical, torch.tensor([-5.0, 0.0, 5.0]))

    def test_surrogate_derivative_matches_patent(self):
        potential = torch.tensor([-2.0, -0.5, 0.0, 0.8, 3.0], requires_grad=True)
        spike = surrogate.Sigmoid(alpha=1.0)(potential)
        spike.sum().backward()
        expected = torch.exp(-potential.detach()) / (1 + torch.exp(-potential.detach())).square()
        torch.testing.assert_close(potential.grad, expected)
        self.assertTrue(set(spike.detach().tolist()).issubset({0.0, 1.0}))

    def test_bptt_reaches_both_dendrites_and_alpha(self):
        node = MultiCompartmentNode(ModelConfig(2))
        basal = torch.full((4, 2), 0.5, requires_grad=True)
        apical = torch.full((4, 2), 0.3, requires_grad=True)
        node(basal, apical)[-1].sum().backward()
        for gradient in (basal.grad, apical.grad, node.alpha.grad):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
        self.assertGreater(basal.grad[0].abs().sum().item(), 0)
        self.assertGreater(apical.grad[0].abs().sum().item(), 0)

    def test_neuron_reset_and_input_validation(self):
        node = MultiCompartmentNode(ModelConfig(2))
        with self.assertRaises(ValueError):
            node(torch.ones(2, 3), torch.ones(2, 4))
        node(torch.ones(2, 3), torch.ones(2, 3))
        with self.assertRaises(ValueError):
            node(torch.ones(2, 4), torch.ones(2, 4))
        node.reset()
        self.assertEqual((node.v_basal, node.v_apical, node.v_soma), (0.0, 0.0, 0.0))
        self.assertEqual(node(torch.ones(2, 4), torch.ones(2, 4)).shape, (2, 4))


class NetworkTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.config = ModelConfig(3, initial_channels=4, growth_rate=4, dense_blocks=2, time_steps=4)

    def test_encoder_is_called_once_and_cached(self):
        model = MCDCSNN(self.config).eval()
        calls = []
        handle = model.encoder.lif.register_forward_hook(lambda *args: calls.append(1))
        try:
            encoded = model.encoder(torch.randn(2, 1, 16, 16))
        finally:
            handle.remove()
            model.reset()
        self.assertEqual(len(calls), 1)
        for step in encoded[1:]:
            torch.testing.assert_close(step, encoded[0])
        self.assertTrue(set(encoded.detach().flatten().tolist()).issubset({0.0, 1.0}))

    def test_dense_connections_and_default_output_shape(self):
        model = MCDCSNN(ModelConfig(6)).eval()
        channels = []
        handles = [block.register_forward_hook(lambda m, i, o: channels.append(o.shape[2]))
                   for block in model.dense_layers]
        try:
            output = model(torch.randn(2, 1, 16, 16))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(channels, [32, 48, 64, 80, 96])
        self.assertEqual(tuple(output.shape), (10, 2, 6))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 43995)

    def test_batches_are_independent_and_variable_size(self):
        model = MCDCSNN(self.config).eval()
        image = torch.randn(2, 1, 16, 16)
        with torch.no_grad():
            first = model(image)
            model(torch.randn(1, 1, 12, 12))
            second = model(image)
            together = torch.cat([model(image[index:index + 1]) for index in range(2)], dim=1)
        torch.testing.assert_close(first, second)
        torch.testing.assert_close(first, together)
        self.assertTrue(all(block.node.v_soma == 0.0 for block in model.dense_layers))

    def test_two_training_batches_update_every_path(self):
        model = MCDCSNN(self.config)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        before = model.dense_layers[0].basal_path[0].weight.detach().clone()
        for batch_size in (3, 1):
            optimizer.zero_grad(set_to_none=True)
            scores = model(torch.randn(batch_size, 1, 16, 16)).sum(0)
            loss = torch.nn.functional.cross_entropy(scores, torch.arange(batch_size) % 3)
            loss.backward()
            for block in model.dense_layers:
                for parameter in (block.node.alpha, block.basal_path[0].weight, block.apical_path[0].weight):
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(parameter.grad.abs().sum().item(), 0)
            optimizer.step()
        self.assertFalse(torch.equal(before, model.dense_layers[0].basal_path[0].weight))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_forward_backward(self):
        model = MCDCSNN(self.config).cuda()
        output = model(torch.randn(2, 1, 16, 16, device="cuda"))
        output.sum().backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(all(torch.isfinite(block.node.alpha.grad).all() for block in model.dense_layers))

    def test_invalid_configuration(self):
        for values in ({"time_steps": 0}, {"tau_basal": 1.0}, {"threshold": -1}, {"dropout": 1.0}):
            with self.assertRaises(ValueError):
                ModelConfig(2, **values)


if __name__ == "__main__":
    unittest.main()
