"""v0.2: dendritas con campo receptivo (cada rama ve solo una parte de la entrada).

En la v0.1 cada rama veía todas las entradas, así que una capa dendrítica era en
el fondo un perceptrón reordenado. Aquí, siguiendo a Chavlis y Poirazi (2025),
cada rama solo recibe unos pocos píxeles:

- ``local_fields``: un parche cuadrado (p. ej. 4×4) cerca del «centro» de su
  neurona, como las dendritas reales, que cubren una zona cercana al soma.
- ``random_fields``: el mismo número de píxeles, pero elegidos al azar en toda la
  imagen. Es el control para separar «estructura local» de «simple dispersión».

``SparseLinear`` es una capa clásica en la que cada unidad ve solo unas pocas
entradas al azar: el control «perceptrón disperso» con los mismos parámetros.

Los campos se guardan como índices de entrada (no como máscaras de 784
columnas), así que cada rama solo tiene los pesos que de verdad usa.
"""
from __future__ import annotations

import numpy as np

from .nn import DendriticLayer, Module, Parameter
from .tensor import Tensor


def gather_dot(x: Tensor, idx: np.ndarray, W: Tensor) -> Tensor:
    """``out[n, …] = Σ_f x[n, idx[…, f]] · W[…, f]``.

    Producto escalar de cada rama con sus propias entradas. ``x`` es la entrada
    de la red (no necesita gradiente); ``idx`` y ``W`` tienen la misma forma.
    """
    if x.requires_grad:
        raise ValueError("gather_dot solo se usa en la primera capa (entrada sin gradiente)")
    n = x.shape[0]
    xg = x.data[:, idx.ravel()].reshape((n,) + idx.shape)
    out = np.einsum("n...f,...f->n...", xg, W.data)

    def bw(g):
        W._accum(np.einsum("n...,n...f->...f", g, xg))

    return W._make(out, (W,), "gather_dot", bw)


# ---------------------------------------------------------------------- campos receptivos
def local_fields(neurons: int, branches: int, image: tuple[int, int] = (28, 28), field: int = 4,
                 spread: int = 5, margin: int = 3, rng: np.random.Generator | None = None) -> np.ndarray:
    """Índices (neuronas, ramas, field²): cada rama ve un parche ``field×field``
    a menos de ``spread`` píxeles del centro de su neurona."""
    rng = rng or np.random.default_rng()
    H, W = image
    dy, dx = np.meshgrid(np.arange(field), np.arange(field), indexing="ij")
    idx = np.zeros((neurons, branches, field * field), dtype=np.int64)
    for j in range(neurons):
        cy, cx = rng.integers(margin, H - margin), rng.integers(margin, W - margin)
        for b in range(branches):
            y0 = int(np.clip(cy + rng.integers(-spread, spread + 1) - field // 2, 0, H - field))
            x0 = int(np.clip(cx + rng.integers(-spread, spread + 1) - field // 2, 0, W - field))
            idx[j, b] = ((y0 + dy) * W + (x0 + dx)).ravel()
    return idx


def random_fields(neurons: int, branches: int, inputs: int = 784, fan_in: int = 16,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Índices (neuronas, ramas, fan_in): cada rama ve ``fan_in`` entradas al azar."""
    rng = rng or np.random.default_rng()
    idx = np.zeros((neurons, branches, fan_in), dtype=np.int64)
    for j in range(neurons):
        for b in range(branches):
            idx[j, b] = rng.choice(inputs, fan_in, replace=False)
    return idx


# ---------------------------------------------------------------------- capas
class ReceptiveDendriticLayer(DendriticLayer):
    """Capa dendrítica en la que cada rama solo ve las entradas de su campo."""

    def __init__(self, fields: np.ndarray, inputs: int = 784, branch_act: str = "relu",
                 soma_act: str | None = "relu", combine: str = "sum",
                 rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng()
        K, B, F = fields.shape
        super().__init__(F, K, B, branch_act, soma_act, combine, rng)
        self.in_features = inputs
        self.fan_in = F
        self.fields = fields.astype(np.int64)
        escala = np.sqrt(2.0 / F) if branch_act == "relu" else np.sqrt(1.0 / F)
        self.W.data = rng.normal(size=(K, B, F)) * escala
        self.c.data = np.zeros((K, B))

    def forward(self, x):
        h = self._branch(gather_dot(x, self.fields, self.W) + self.c)   # (n, K, B)
        gm = self.g * self.mask
        if self.combine == "sum":
            a = (h * gm).sum(axis=2) + self.b
        else:
            p = (h * gm + 1.0).prod(axis=2)
            a = p * self.s + self.b
            self.last_prod = p
        y = self._soma(a)
        self.last_in, self.last_branch, self.last_pre, self.last_out = x, h, a, y
        return y

    def num_params(self) -> int:
        vivas = int(self.mask.sum())
        escala = self.out_features if self.combine == "prod" else 0
        return vivas * (self.fan_in + 2) + self.out_features + escala

    def _expand(self) -> None:
        super()._expand()
        K, _, F = self.fields.shape
        self.fields = np.concatenate([self.fields, np.zeros((K, 1, F), dtype=np.int64)], axis=1)

    def grow(self, neuron: int, w: np.ndarray, c: float, epoch: int = 0, field: np.ndarray | None = None) -> int:
        slot = super().grow(neuron, w, c, epoch)
        if field is not None:
            self.fields[neuron, slot] = field
        return slot

    def __repr__(self):
        return (f"ReceptiveDendriticLayer({self.in_features} → {self.out_features}, "
                f"ramas={int(self.mask.sum())}, entradas por rama={self.fan_in})")


class SparseLinear(Module):
    """Capa lineal en la que cada unidad solo ve sus ``fan_in`` entradas."""

    def __init__(self, fields: np.ndarray, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng()
        U, F = fields.shape
        self.fields = fields.astype(np.int64)
        self.W = Parameter(rng.normal(size=(U, F)) * np.sqrt(2.0 / F))
        self.b = Parameter(np.zeros(U))

    def forward(self, x):
        return gather_dot(x, self.fields, self.W) + self.b

    def __repr__(self):
        return f"SparseLinear(unidades={self.fields.shape[0]}, entradas por unidad={self.fields.shape[1]})"


def sparse_fields(units: int, inputs: int = 784, fan_in: int = 16,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return np.stack([rng.choice(inputs, fan_in, replace=False) for _ in range(units)])
