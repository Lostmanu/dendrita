"""Comprueba cada operación del motor autograd contra gradientes numéricos."""
import unittest

import numpy as np

from dendrita import Tensor, cross_entropy


def numeric_grads(f, arrays, eps=1e-6):
    grads = []
    for a in arrays:
        g = np.zeros_like(a)
        for idx in np.ndindex(a.shape):
            old = a[idx]
            a[idx] = old + eps
            fp = f()
            a[idx] = old - eps
            fm = f()
            a[idx] = old
            g[idx] = (fp - fm) / (2 * eps)
        grads.append(g)
    return grads


class GradCheck(unittest.TestCase):
    def check(self, build, *shapes, seed=0):
        rng = np.random.default_rng(seed)
        arrays = [rng.normal(size=s) for s in shapes]
        tensors = [Tensor(a, requires_grad=True) for a in arrays]
        build(*tensors).backward()
        numeric = numeric_grads(lambda: build(*[Tensor(a) for a in arrays]).item(), arrays)
        for t, n in zip(tensors, numeric):
            np.testing.assert_allclose(t.grad, n, rtol=1e-5, atol=1e-7)

    def test_broadcast_add_mul_pow(self):
        self.check(lambda a, b: ((a * b + b) ** 2).sum(), (3, 4), (1, 4))
        self.check(lambda a, b: ((a + b) * a).sum(), (2, 3, 4), (4,))

    def test_sub_div_neg_reflected(self):
        self.check(lambda a, b: (a / (b * b + 1.0) - b).sum(), (3, 4), (3, 4))
        self.check(lambda a: ((2.0 - a + 1.0 / (a * a + 2.0)) * (-a)).mean(), (5,))

    def test_matmul(self):
        self.check(lambda a, b: (a @ b).tanh().sum(), (3, 4), (4, 5))

    def test_reductions(self):
        self.check(lambda a: (a.sum(axis=1) ** 2).mean() + a.mean(axis=0, keepdims=True).sum(), (3, 4))
        self.check(lambda a: (a.sum(axis=(0, 2)) ** 2).sum(), (2, 3, 4))

    def test_prod(self):
        self.check(lambda a: (a.prod(axis=2) * 1.5).sum(), (2, 3, 4))
        self.check(lambda a: a.prod(axis=0).sum(), (3, 5))

    def test_prod_with_zero_factor(self):
        a = Tensor(np.array([[2.0, 0.0, 3.0]]), requires_grad=True)
        a.prod(axis=1).sum().backward()
        np.testing.assert_allclose(a.grad, [[0.0, 6.0, 0.0]])

    def test_elementwise(self):
        self.check(lambda a: ((a.exp() + 1.0).log() * a.sigmoid()).sum(), (4, 3))
        self.check(lambda a: (a.relu() * a).sum(), (4, 3))

    def test_shape_ops(self):
        self.check(lambda a: (a.reshape(2, 6).T * a.reshape(6, 2)).sum(), (3, 4))
        self.check(lambda a: (a.transpose(2, 0, 1) ** 2 * 0.5).sum(), (2, 3, 4))

    def test_logsumexp_and_cross_entropy(self):
        targets = np.array([0, 2, 1, 2])
        self.check(lambda a: a.logsumexp(axis=1, keepdims=False).sum(), (4, 3))
        self.check(lambda a: cross_entropy(a * 3.0, targets), (4, 3))

    def test_shared_node_accumulates(self):
        # x se usa por dos caminos: los gradientes deben sumarse
        self.check(lambda a: (a * a + a.tanh() * a).sum(), (3, 3))


if __name__ == "__main__":
    unittest.main()
