"""Capa dendrítica, crecimiento, poda y optimizadores."""
import unittest

import numpy as np

from dendrita import (Adam, Gardener, Tensor, cross_entropy, dendritic_net, fit, mlp, no_grad)
from dendrita.data import moons, spirals
from dendrita.nn import DendriticLayer
from test_autograd import numeric_grads


class DendriticLayerTest(unittest.TestCase):
    def test_gradients_match_numeric(self):
        rng = np.random.default_rng(1)
        layer = DendriticLayer(3, 4, branches=3, rng=rng)
        layer.prune(1, 2)  # una rama muerta no debe recibir gradiente
        X = rng.normal(size=(6, 3))
        targets = rng.integers(0, 4, 6)

        def loss():
            return cross_entropy(layer(Tensor(X)) * 2.0, targets)

        loss().backward()
        params = [layer.W, layer.c, layer.g, layer.b]
        numeric = numeric_grads(lambda: loss().item(), [p.data for p in params])
        for p, n in zip(params, numeric):
            np.testing.assert_allclose(p.grad, n, rtol=1e-5, atol=1e-7)
        self.assertTrue(np.all(layer.W.grad[1, 2] == 0))

    def test_multiplicative_gradients_match_numeric(self):
        rng = np.random.default_rng(2)
        layer = DendriticLayer(3, 4, branches=3, combine="prod", rng=rng)
        layer.prune(0, 1)
        X = rng.normal(size=(6, 3))
        targets = rng.integers(0, 4, 6)

        def loss():
            return cross_entropy(layer(Tensor(X)) * 2.0, targets)

        loss().backward()
        params = [layer.W, layer.c, layer.g, layer.b, layer.s]
        numeric = numeric_grads(lambda: loss().item(), [p.data for p in params])
        for p, n in zip(params, numeric):
            np.testing.assert_allclose(p.grad, n, rtol=1e-5, atol=1e-7)

    def test_multiplicative_growth_preserves_function(self):
        net = dendritic_net([2, 5, 5, 2], branches=2, combine="prod", seed=0)
        X = np.random.default_rng(0).normal(size=(20, 2))
        with no_grad():
            antes = net(Tensor(X)).data.copy()
        net.dendritic_layers()[1].grow(3, np.ones(5), -0.2)
        with no_grad():
            np.testing.assert_allclose(net(Tensor(X)).data, antes)

    def test_growth_preserves_function(self):
        net = dendritic_net([2, 5, 5, 2], seed=0)
        X = np.random.default_rng(0).normal(size=(20, 2))
        with no_grad():
            antes = net(Tensor(X)).data.copy()
        layer = net.dendritic_layers()[0]
        for _ in range(3):  # supera la capacidad inicial → la capa se amplía
            layer.grow(2, np.array([1.0, -2.0]), 0.3)
        with no_grad():
            despues = net(Tensor(X)).data
        np.testing.assert_allclose(antes, despues)
        self.assertEqual(layer.active_branches()[2], 4)
        self.assertEqual(layer.capacity, 4)

    def test_param_count_counts_only_live_branches(self):
        layer = DendriticLayer(3, 2, branches=2)
        self.assertEqual(layer.num_params(), 2 * 2 * (3 + 2) + 2)
        layer.prune(0, 1)
        self.assertEqual(layer.num_params(), 3 * (3 + 2) + 2)

    def test_adam_survives_shape_change(self):
        net = dendritic_net([2, 3, 2], seed=0)
        opt = Adam(net.parameters(), lr=0.01)
        X, y = moons(64, seed=0)
        for paso in range(5):
            loss = cross_entropy(net(Tensor(X)), y)
            net.zero_grad()
            loss.backward()
            opt.step()
            if paso == 2:
                net.dendritic_layers()[0].grow(0, np.array([0.5, 0.5]), 0.0)
        for p in net.parameters():
            m, v = opt.state[id(p)]
            self.assertEqual(m.shape, p.data.shape)


class GardenerTest(unittest.TestCase):
    def test_prune_keeps_one_branch_and_output(self):
        net = dendritic_net([2, 4, 2], branches=3, seed=0)
        layer = net.dendritic_layers()[0]
        layer.g.data[:, 1:] = 1e-6          # ramas que casi no aportan
        X, _ = moons(100, seed=1)
        with no_grad():
            antes = net(Tensor(X)).data.copy()
        jardinero = Gardener(net, Adam(net.parameters()), min_age=0)
        eventos = jardinero.prune(epoch=10, X=X)
        self.assertEqual(len(eventos), 8)
        self.assertTrue(np.all(layer.active_branches() == 1))
        with no_grad():
            np.testing.assert_allclose(net(Tensor(X)).data, antes, atol=1e-4)

    def test_sprout_picks_useful_branch(self):
        X, y = spirals(300, seed=0)
        net = dendritic_net([2, 4, 2], seed=0)
        opt = Adam(net.parameters(), lr=0.02)
        jardinero = Gardener(net, opt, sprouts=3, seed=0)
        eventos = jardinero.sprout(epoch=0, X=X, y=y)
        self.assertEqual(len(eventos), 3)
        self.assertTrue(all(e.score > 0 for e in eventos))

    def test_end_to_end_growth_improves_spirals(self):
        X, y = spirals(400, seed=3)
        net = dendritic_net([2, 6, 6, 2], seed=3)
        opt = Adam(net.parameters(), lr=0.02)
        jardinero = Gardener(net, opt, patience=25, sprouts=3, seed=3)
        params0 = net.num_params()
        hist = fit(net, X, y, epochs=600, gardener=jardinero)
        self.assertTrue(any(e["kind"] == "sprout" for e in hist["events"]))
        self.assertGreater(net.num_params(), params0)
        self.assertLess(hist["loss"][-1], hist["loss"][0])


class LearningTest(unittest.TestCase):
    def test_mlp_learns_moons(self):
        X, y = moons(400, seed=0)
        net = mlp([2, 16, 2], seed=0)
        hist = fit(net, X, y, epochs=300, lr=0.03)
        self.assertGreater(hist["acc"][-1], 0.95)


if __name__ == "__main__":
    unittest.main()
