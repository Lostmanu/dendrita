"""Conjuntos de datos sintéticos en 2D (no hace falta descargar nada)."""
from __future__ import annotations

import numpy as np


def spirals(n: int = 1000, classes: int = 2, turns: float = 1.75, noise: float = 0.15,
            seed: int | None = None):
    """Espirales entrelazadas: el clásico problema difícil para redes pequeñas."""
    rng = np.random.default_rng(seed)
    por_clase = n // classes
    X, y = [], []
    for k in range(classes):
        r = np.sqrt(rng.uniform(0.02, 1.0, por_clase))  # densidad uniforme en área
        theta = 2 * np.pi * (k / classes + turns * r) + rng.normal(0, noise, por_clase)
        X.append(np.c_[r * np.cos(theta), r * np.sin(theta)])
        y.append(np.full(por_clase, k))
    return _shuffle(np.vstack(X), np.concatenate(y), rng)


def checkerboard(n: int = 1000, tiles: int = 4, seed: int | None = None):
    """Tablero de ajedrez: muchas fronteras rectas que encajar."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    celdas = np.floor((X + 1) / 2 * tiles).astype(int)
    y = (celdas.sum(axis=1) % 2).astype(int)
    return X, y


def circles(n: int = 1000, rings: int = 3, noise: float = 0.06, seed: int | None = None):
    """Anillos concéntricos que alternan de clase."""
    rng = np.random.default_rng(seed)
    k = rng.integers(0, rings, n)
    r = (k + 0.5) / rings + rng.normal(0, noise, n)
    theta = rng.uniform(0, 2 * np.pi, n)
    X = np.c_[r * np.cos(theta), r * np.sin(theta)]
    return X, (k % 2).astype(int)


def moons(n: int = 1000, noise: float = 0.12, seed: int | None = None):
    rng = np.random.default_rng(seed)
    m = n // 2
    t = rng.uniform(0, np.pi, m)
    a = np.c_[np.cos(t), np.sin(t)]
    b = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    X = np.vstack([a, b]) + rng.normal(0, noise, (2 * m, 2))
    X = (X - X.mean(axis=0)) / 1.2
    return _shuffle(X, np.r_[np.zeros(m, int), np.ones(m, int)], rng)


DATASETS = {"spirals": spirals, "checkerboard": checkerboard, "circles": circles, "moons": moons}


def train_test_split(X, y, test: float = 0.3, seed: int | None = None):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    corte = int(len(X) * (1 - test))
    tr, te = idx[:corte], idx[corte:]
    return X[tr], y[tr], X[te], y[te]


def _shuffle(X, y, rng):
    idx = rng.permutation(len(X))
    return X[idx], y[idx]
