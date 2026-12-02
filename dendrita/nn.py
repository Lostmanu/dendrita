"""Capas y modelos: clásicos (Linear, MLP) y dendríticos (DendriticLayer).

La idea central: en el cerebro, una neurona piramidal no suma sus entradas sin
más. Sus dendritas forman ramas que procesan las señales de forma no lineal
por separado, y el cuerpo celular (soma) combina esas ramas. Poirazi, Brannon y
Mel (2003) mostraron que una sola neurona así se comporta como una red de dos
capas. ``DendriticLayer`` lleva esa idea a una capa entrenable:

    rama b de la neurona j:   h_jb = σ(w_jb · x + c_jb)
    soma de la neurona j:     y_j  = φ( Σ_b g_jb · h_jb + b_j )

El número de ramas de cada neurona es variable: las ramas pueden brotar y
podarse durante el entrenamiento (ver ``dendrita.growth``).
"""
from __future__ import annotations

import numpy as np

from .tensor import DTYPE, Tensor

ACTIVATIONS = {
    "tanh": (lambda t: t.tanh(), np.tanh),
    "relu": (lambda t: t.relu(), lambda a: np.maximum(a, 0.0)),
    "sigmoid": (lambda t: t.sigmoid(), lambda a: 0.5 * (1.0 + np.tanh(0.5 * a))),
    "identity": (lambda t: t, lambda a: a),
}


def _activation(name: str | None):
    key = name or "identity"
    if key not in ACTIVATIONS:
        raise ValueError(f"activación desconocida: {name!r}")
    return ACTIVATIONS[key]


class Parameter(Tensor):
    def __init__(self, data):
        super().__init__(data, requires_grad=True)


class Module:
    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def __call__(self, x) -> Tensor:
        return self.forward(Tensor._wrap(x))

    def children(self):
        for v in vars(self).values():
            if isinstance(v, Module):
                yield v
            elif isinstance(v, (list, tuple)):
                yield from (m for m in v if isinstance(m, Module))

    def modules(self):
        yield self
        for c in self.children():
            yield from c.modules()

    def own_parameters(self):
        return [v for v in vars(self).values() if isinstance(v, Parameter)]

    def parameters(self):
        params = list(self.own_parameters())
        for c in self.children():
            params.extend(c.parameters())
        return params

    def num_params(self) -> int:
        """Parámetros que de verdad participan en el cálculo."""
        return sum(p.size for p in self.own_parameters()) + sum(c.num_params() for c in self.children())

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None


class Activation(Module):
    def __init__(self, name: str):
        self.name = name
        self._fn = _activation(name)[0]

    def forward(self, x):
        return self._fn(x)

    def __repr__(self):
        return f"Activation({self.name})"


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng()
        limite = np.sqrt(6.0 / (in_features + out_features))  # Xavier/Glorot
        self.W = Parameter(rng.uniform(-limite, limite, (in_features, out_features)))
        self.b = Parameter(np.zeros(out_features))

    def forward(self, x):
        return x @ self.W + self.b

    def __repr__(self):
        return f"Linear({self.W.shape[0]} -> {self.W.shape[1]})"   # ASCII: la consola de Windows no siempre tiene «→»


class Sequential(Module):
    def __init__(self, *layers: Module):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def dendritic_layers(self):
        return [m for m in self.layers if isinstance(m, DendriticLayer)]

    def __repr__(self):
        cuerpo = "\n".join(f"  {layer!r}" for layer in self.layers)
        return f"Sequential(\n{cuerpo}\n)"


class DendriticLayer(Module):
    """Capa de neuronas dendríticas con número de ramas variable por neurona.

    Los pesos se guardan con una capacidad ``B`` (ramas por neurona) y una
    máscara indica qué ramas están vivas. Las ramas muertas no aportan nada al
    cálculo, no reciben gradiente y no se cuentan como parámetros.
    """

    def __init__(self, in_features: int, out_features: int, branches: int = 1,
                 branch_act: str = "tanh", soma_act: str | None = "tanh",
                 combine: str = "sum", rng: np.random.Generator | None = None):
        if combine not in ("sum", "prod"):
            raise ValueError("combine debe ser 'sum' o 'prod'")
        rng = rng or np.random.default_rng()
        K, B, d = out_features, branches, in_features
        self.in_features, self.out_features = d, K
        self.branch_act, self.soma_act, self.combine = branch_act, soma_act, combine
        self._branch, self.branch_np = _activation(branch_act)
        self._soma, self.soma_np = _activation(soma_act)

        self.W = Parameter(rng.normal(0.0, 1.0 / np.sqrt(d), (K, B, d)))
        self.c = Parameter(rng.normal(0.0, 0.1, (K, B)))
        signo = rng.choice([-1.0, 1.0], size=(K, B))
        self.g = Parameter(signo * rng.uniform(0.5, 1.5, (K, B)) / np.sqrt(B))
        self.b = Parameter(np.zeros(K))
        # En modo multiplicativo el soma tiene además una escala por neurona.
        self.s = Parameter(np.ones(K)) if combine == "prod" else None
        self.mask = np.ones((K, B), dtype=DTYPE)
        self.birth = np.zeros((K, B), dtype=np.int64)  # época en que nació cada rama

        self.last_in = self.last_branch = self.last_pre = self.last_out = None
        self.last_prod = None

    # ------------------------------------------------------------------ cálculo
    def forward(self, x):
        K, B, d = self.W.shape
        n = x.shape[0]
        z = x @ self.W.reshape(K * B, d).T + self.c.reshape(K * B)  # (n, K·B)
        h = self._branch(z.reshape(n, K, B))                          # (n, K, B)
        gm = self.g * self.mask
        if self.combine == "sum":
            a = (h * gm).sum(axis=2) + self.b                         # (n, K)
        else:
            # Dendritas multiplicativas: cada rama es un factor (1 + g·h).
            # Una rama con g = 0 (o muerta) vale 1 y no cambia nada.
            p = (h * gm + 1.0).prod(axis=2)                           # (n, K)
            a = p * self.s + self.b
            self.last_prod = p
        y = self._soma(a)
        self.last_in, self.last_branch, self.last_pre, self.last_out = x, h, a, y
        return y

    # ------------------------------------------------------------------ estructura
    @property
    def capacity(self) -> int:
        return self.W.shape[1]

    def active_branches(self) -> np.ndarray:
        return self.mask.sum(axis=1).astype(int)

    def num_params(self) -> int:
        vivas = int(self.mask.sum())
        escala = self.out_features if self.combine == "prod" else 0
        return vivas * (self.in_features + 2) + self.out_features + escala

    def _expand(self) -> None:
        """Añade un hueco más de rama a todas las neuronas (inicialmente muerto)."""
        K, _, d = self.W.shape
        self.W.data = np.concatenate([self.W.data, np.zeros((K, 1, d))], axis=1)
        self.c.data = np.concatenate([self.c.data, np.zeros((K, 1))], axis=1)
        self.g.data = np.concatenate([self.g.data, np.zeros((K, 1))], axis=1)
        self.mask = np.concatenate([self.mask, np.zeros((K, 1))], axis=1)
        self.birth = np.concatenate([self.birth, np.zeros((K, 1), dtype=np.int64)], axis=1)

    def grow(self, neuron: int, w: np.ndarray, c: float, epoch: int = 0) -> int:
        """Hace brotar una rama nueva en ``neuron``. Devuelve el hueco usado.

        La ganancia de la rama empieza en 0, así que la función de la red no
        cambia en el momento del brote: el entrenamiento decide cuánto pesa.
        """
        libres = np.flatnonzero(self.mask[neuron] == 0)
        if libres.size == 0:
            self._expand()
            slot = self.capacity - 1
        else:
            slot = int(libres[0])
        self.W.data[neuron, slot] = w
        self.c.data[neuron, slot] = c
        self.g.data[neuron, slot] = 0.0
        self.mask[neuron, slot] = 1.0
        self.birth[neuron, slot] = epoch
        return slot

    def prune(self, neuron: int, slot: int) -> None:
        self.mask[neuron, slot] = 0.0
        self.W.data[neuron, slot] = 0.0
        self.c.data[neuron, slot] = 0.0
        self.g.data[neuron, slot] = 0.0

    def __repr__(self):
        ramas = self.active_branches()
        return (f"DendriticLayer({self.in_features} -> {self.out_features}, "
                f"ramas/neurona={ramas.tolist()}, act_rama={self.branch_act}, act_soma={self.soma_act}, "
                f"soma={self.combine})")


# ---------------------------------------------------------------------- constructores
def mlp(sizes: list[int], act: str = "tanh", seed: int | None = None) -> Sequential:
    """Perceptrón multicapa clásico, p. ej. ``mlp([2, 16, 16, 2])``."""
    rng = np.random.default_rng(seed)
    capas: list[Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        capas.append(Linear(a, b, rng))
        if i < len(sizes) - 2:
            capas.append(Activation(act))
    return Sequential(*capas)


def dendritic_net(sizes: list[int], branches: int = 1, branch_act: str = "tanh",
                  soma_act: str | None = "tanh", combine: str = "sum",
                  seed: int | None = None) -> Sequential:
    """Red dendrítica: capas ocultas dendríticas y una lectura lineal final.

    ``dendritic_net([2, 8, 8, 2])`` → 2 entradas, dos capas de 8 neuronas
    dendríticas y 2 salidas. ``combine="prod"`` usa dendritas multiplicativas.
    """
    rng = np.random.default_rng(seed)
    capas: list[Module] = [
        DendriticLayer(a, b, branches, branch_act, soma_act, combine, rng)
        for a, b in zip(sizes[:-2], sizes[1:-1])
    ]
    capas.append(Linear(sizes[-2], sizes[-1], rng))
    return Sequential(*capas)
