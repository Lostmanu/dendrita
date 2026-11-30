"""Bucle de entrenamiento sencillo, con jardinero opcional."""
from __future__ import annotations

import numpy as np

from .growth import Gardener
from .nn import Module
from .optim import Adam
from .tensor import Tensor, cross_entropy, no_grad


def accuracy(model: Module, X: np.ndarray, y: np.ndarray) -> float:
    with no_grad():
        return float((model(Tensor(X)).data.argmax(axis=1) == y).mean())


def fit(model: Module, X: np.ndarray, y: np.ndarray, epochs: int = 2000, lr: float = 0.01,
        optimizer=None, gardener: Gardener | None = None, batch_size: int | None = None,
        callback=None, seed: int | None = None, verbose: int = 0) -> dict:
    """Entrena ``model`` con entropía cruzada.

    Si se pasa un ``gardener``, se usa su optimizador y en cada meseta la red
    poda y hace brotar ramas. ``callback(epoch, model, loss, acc, events)`` se
    llama al final de cada época.
    """
    if gardener is not None:
        opt = gardener.optimizer
    else:
        opt = optimizer or Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n = len(X)
    bs = batch_size or n
    hist = {"loss": [], "acc": [], "params": [], "events": []}

    for epoch in range(epochs):
        orden = rng.permutation(n) if bs < n else np.arange(n)
        perdida, aciertos = 0.0, 0
        for i in range(0, n, bs):
            idx = orden[i:i + bs]
            logits = model(Tensor(X[idx]))
            loss = cross_entropy(logits, y[idx])
            model.zero_grad()
            loss.backward()
            opt.step()
            perdida += loss.item() * len(idx)
            aciertos += int((logits.data.argmax(axis=1) == y[idx]).sum())
        perdida /= n
        acc = aciertos / n

        eventos = gardener.observe(epoch, perdida, X, y) if gardener is not None else []
        hist["loss"].append(perdida)
        hist["acc"].append(acc)
        hist["params"].append(model.num_params())
        hist["events"].extend(e.to_dict() for e in eventos)
        if callback is not None:
            callback(epoch, model, perdida, acc, eventos)
        if verbose and (epoch % verbose == 0 or epoch == epochs - 1):
            extra = f"  +{len(eventos)} eventos" if eventos else ""
            print(f"época {epoch:5d}  pérdida {perdida:.4f}  acierto {acc:.3f}  "
                  f"parámetros {model.num_params()}{extra}")
    return hist
