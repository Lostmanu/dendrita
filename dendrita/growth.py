"""El Jardinero: hace brotar ramas dendríticas donde el error lo pide y poda las inútiles.

Algoritmo (en cada meseta del entrenamiento):

1. **Poda.** Mide cuánto mueve cada rama al soma: ``|g_jb| · std(h_jb)``. Las
   ramas con aporte menor que ``prune_tol`` (y edad suficiente) se eliminan.
   Su aporte medio se traslada al sesgo de la neurona, así la poda casi no
   cambia la salida.

2. **Brote.** Calcula la señal de error que llega al soma de cada neurona,
   ``e_j = ∂L/∂a_j``. Para una rama candidata con activación ``h`` y ganancia
   inicial 0, la derivada de la pérdida respecto a esa ganancia es
   ``∂L/∂g = Σ_i e_ij · h_i``. Cuanto mayor su valor absoluto, más rápido
   puede bajar la pérdida esa rama. Se generan candidatas (direcciones
   aleatorias y la dirección del propio gradiente, con varios umbrales y
   pendientes), se puntúan con esa fórmula y brotan las mejores de toda la red.

Como la rama nueva nace con ganancia 0, la red calcula exactamente lo mismo
justo después del brote: crecer nunca rompe lo ya aprendido.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .nn import DendriticLayer, Module
from .tensor import Tensor, cross_entropy, no_grad


@dataclass
class Event:
    epoch: int
    kind: str      # "sprout" (brote) o "prune" (poda)
    layer: int
    neuron: int
    slot: int
    score: float

    def to_dict(self):
        return asdict(self)


class Gardener:
    def __init__(self, model: Module, optimizer, patience: int = 40, min_delta: float = 0.01,
                 sprouts: int = 2, candidates: int = 48, offsets: int = 6, max_branches: int = 8,
                 prune_tol: float = 0.02, min_age: int | None = None, max_params: int | None = None,
                 warmup: int = 0, seed: int | None = None):
        self.model = model
        self.optimizer = optimizer
        self.patience = patience
        self.min_delta = min_delta
        self.sprouts = sprouts
        self.candidates = candidates
        self.offsets = offsets
        self.max_branches = max_branches
        self.prune_tol = prune_tol
        self.min_age = patience if min_age is None else min_age
        self.max_params = max_params
        self.warmup = warmup
        self.rng = np.random.default_rng(seed)
        self.best = np.inf
        self.last_change = 0
        self.history: list[Event] = []

    @property
    def layers(self) -> list[DendriticLayer]:
        return [m for m in self.model.modules() if isinstance(m, DendriticLayer)]

    # ------------------------------------------------------------------ bucle
    def observe(self, epoch: int, loss: float, X: np.ndarray, y: np.ndarray) -> list[Event]:
        """Llamar una vez por época. Devuelve los eventos de brote/poda ocurridos."""
        if loss < self.best * (1.0 - self.min_delta):
            self.best = loss
            self.last_change = epoch
            return []
        if epoch < self.warmup or epoch - self.last_change < self.patience:
            return []

        eventos = self.prune(epoch, X)
        eventos += self.sprout(epoch, X, y)
        self.best = loss
        self.last_change = epoch
        self.history.extend(eventos)
        return eventos

    # ------------------------------------------------------------------ poda
    def prune(self, epoch: int, X: np.ndarray) -> list[Event]:
        with no_grad():
            self.model(Tensor(X))
        eventos = []
        for li, layer in enumerate(self.layers):
            h = layer.last_branch.data                     # (n, K, B)
            aporte = np.abs(layer.g.data) * h.std(axis=0) * layer.mask
            if layer.combine == "prod":                    # el factor se multiplica por s·P
                aporte *= np.abs(layer.s.data * layer.last_prod.data).mean(axis=0)[:, None]
            media = h.mean(axis=0)
            edad = epoch - layer.birth
            for j in range(layer.out_features):
                vivas = np.flatnonzero(layer.mask[j])
                orden = vivas[np.argsort(aporte[j, vivas])]   # de menor a mayor aporte
                for slot in orden[:-1]:                        # nunca la última rama viva
                    if aporte[j, slot] >= self.prune_tol or edad[j, slot] < self.min_age:
                        continue
                    if layer.combine == "prod":
                        layer.s.data[j] *= 1.0 + layer.g.data[j, slot] * media[j, slot]
                    else:
                        layer.b.data[j] += layer.g.data[j, slot] * media[j, slot]
                    layer.prune(j, int(slot))
                    for p in (layer.W, layer.c, layer.g):
                        self.optimizer.reset_state(p, (j, int(slot)))
                    eventos.append(Event(epoch, "prune", li, j, int(slot), float(aporte[j, slot])))
        return eventos

    # ------------------------------------------------------------------ brote
    def _best_candidates(self, X: np.ndarray, E: np.ndarray, act):
        """Mejor rama candidata para cada neurona: (puntuación, w, c)."""
        n, d = X.shape
        K = E.shape[1]
        rng = self.rng
        filas = np.arange(K)

        def puntuar(Z):
            H = act(Z)
            return H - H.mean(axis=0)  # lo constante ya lo cubre el sesgo del soma

        # a) direcciones aleatorias, compartidas por todas las neuronas
        C = self.candidates
        U = rng.normal(size=(d, C))
        U /= np.linalg.norm(U, axis=0)
        P = X @ U
        umbral = np.sort(P, axis=0)[(rng.uniform(0.05, 0.95, C) * (n - 1)).astype(int), np.arange(C)]
        pendiente = rng.uniform(0.5, 4.0, C) / (P.std(axis=0) + 1e-8)
        S = np.abs(E.T @ puntuar((P - umbral) * pendiente))           # (K, C)
        idx = S.argmax(axis=1)
        mejor = S[filas, idx]
        W = (U * pendiente)[:, idx].T.copy()                           # (K, d)
        c = (-umbral * pendiente)[idx].copy()

        # b) la dirección del gradiente de cada neurona, con varios umbrales
        G = (X - X.mean(axis=0)).T @ E                                 # (d, K)
        G /= np.linalg.norm(G, axis=0) + 1e-12
        Pg = X @ G
        Pg_ord = np.sort(Pg, axis=0)
        std_g = Pg.std(axis=0) + 1e-8
        for _ in range(self.offsets):
            umbral = Pg_ord[(rng.uniform(0.05, 0.95, K) * (n - 1)).astype(int), filas]
            pendiente = rng.uniform(0.5, 4.0, K) / std_g
            s = np.abs((E * puntuar((Pg - umbral) * pendiente)).sum(axis=0))
            gana = s > mejor
            mejor[gana] = s[gana]
            W[gana] = (G * pendiente).T[gana]
            c[gana] = (-umbral * pendiente)[gana]
        return mejor, W, c

    def sprout(self, epoch: int, X: np.ndarray, y: np.ndarray) -> list[Event]:
        loss = cross_entropy(self.model(Tensor(X)), y)
        self.model.zero_grad()
        loss.backward()

        propuestas = []
        for li, layer in enumerate(self.layers):
            E = layer.last_pre.grad
            if E is None:
                continue
            if layer.combine == "prod":
                # a = s·P + b y la rama nueva multiplica P por (1 + g·h):
                # ∂L/∂g = Σ e · s·P · h
                E = E * layer.s.data * layer.last_prod.data
            puntos, W, c = self._best_candidates(layer.last_in.data, E, layer.branch_np)
            activas = layer.active_branches()
            for j in range(layer.out_features):
                if activas[j] < self.max_branches:
                    propuestas.append((puntos[j], li, j, W[j], c[j]))
        self.model.zero_grad()

        propuestas.sort(key=lambda t: -t[0])
        eventos = []
        total = self.model.num_params()
        for score, li, j, w, cj in propuestas[: self.sprouts]:
            layer = self.layers[li]
            coste = layer.in_features + 2
            if self.max_params is not None and total + coste > self.max_params:
                break
            slot = layer.grow(j, w, cj, epoch)
            for p in (layer.W, layer.c, layer.g):
                self.optimizer.reset_state(p, (j, slot))
            total += coste
            eventos.append(Event(epoch, "sprout", li, j, slot, float(score)))
        return eventos
