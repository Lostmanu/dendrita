"""Optimizadores. Toleran que un parámetro cambie de forma (cuando brotan ramas)."""
from __future__ import annotations

import numpy as np


def _fit_to(state: np.ndarray | None, shape: tuple) -> np.ndarray:
    """Devuelve ``state`` ampliado con ceros hasta ``shape`` (o nuevo si no existe)."""
    nuevo = np.zeros(shape)
    if state is not None:
        nuevo[tuple(slice(0, s) for s in state.shape)] = state
    return nuevo


class Optimizer:
    def __init__(self, params, lr: float):
        self.params = list(params)
        self.lr = lr
        self.state: dict[int, list[np.ndarray]] = {}

    def _slots(self, p, n: int) -> list[np.ndarray]:
        st = self.state.get(id(p))
        if st is None or st[0].shape != p.data.shape:
            st = [_fit_to(None if st is None else st[i], p.data.shape) for i in range(n)]
            self.state[id(p)] = st
        return st

    def reset_state(self, p, index) -> None:
        """Borra la memoria del optimizador en una zona de ``p`` (rama nueva o podada)."""
        for s in self._slots(p, self.n_slots):
            s[index] = 0.0

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None


class SGD(Optimizer):
    n_slots = 1

    def __init__(self, params, lr: float = 0.05, momentum: float = 0.9):
        super().__init__(params, lr)
        self.momentum = momentum

    def step(self) -> None:
        for p in self.params:
            if p.grad is None:
                continue
            (v,) = self._slots(p, 1)
            v *= self.momentum
            v += p.grad
            p.data -= self.lr * v


class Adam(Optimizer):
    n_slots = 2

    def __init__(self, params, lr: float = 0.01, betas=(0.9, 0.999), eps: float = 1e-8):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0

    def step(self) -> None:
        self.t += 1
        corr1 = 1.0 - self.b1 ** self.t
        corr2 = 1.0 - self.b2 ** self.t
        for p in self.params:
            if p.grad is None:
                continue
            m, v = self._slots(p, 2)
            m *= self.b1
            m += (1.0 - self.b1) * p.grad
            v *= self.b2
            v += (1.0 - self.b2) * p.grad * p.grad
            p.data -= self.lr * (m / corr1) / (np.sqrt(v / corr2) + self.eps)
