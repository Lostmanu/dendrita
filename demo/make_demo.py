"""Genera demo/data.js: la película del entrenamiento para demo/index.html.

Entrena una Dendrita (que crece) y un MLP clásico de tamaño fijo, con el número de
parámetros más cercano al de la Dendrita al terminar, sobre las espirales de 3
vueltas. Guarda una instantánea de la frontera de decisión y de la estructura de
la red tras la primera época y cada 25 épocas.

Uso:  python demo/make_demo.py [--seed 0] [--epochs 3000]
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from dendrita import Adam, Gardener, Tensor, accuracy, dendritic_net, fit, mlp, no_grad  # noqa: E402
from dendrita.data import spirals, train_test_split  # noqa: E402

GRID = 64
EXTENT = 1.15


def grid_points():
    lin = np.linspace(-EXTENT, EXTENT, GRID)
    gx, gy = np.meshgrid(lin, -lin)  # fila 0 = arriba
    return np.c_[gx.ravel(), gy.ravel()]


def frontier(model, pts) -> str:
    with no_grad():
        z = model(Tensor(pts)).data
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p1 = p[:, 1] / p.sum(axis=1)
    return base64.b64encode(np.round(p1 * 255).astype(np.uint8).tobytes()).decode("ascii")


def structure(net):
    capas = []
    for layer in net.dendritic_layers():
        neuronas = []
        for j in range(layer.out_features):
            ramas = [[int(s), round(float(layer.g.data[j, s]), 3), int(layer.birth[j, s])]
                     for s in np.flatnonzero(layer.mask[j])]
            neuronas.append(ramas)
        capas.append(neuronas)
    return capas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--every", type=int, default=25)
    args = ap.parse_args()

    X, y = spirals(1500, classes=2, turns=3.0, noise=0.08, seed=100 + args.seed)
    Xtr, ytr, Xte, yte = train_test_split(X, y, seed=args.seed)
    pts = grid_points()

    # --- Dendrita
    net = dendritic_net([2, 8, 8, 2], seed=args.seed)
    opt = Adam(net.parameters(), lr=0.01)
    jardinero = Gardener(net, opt, patience=40, sprouts=2, seed=args.seed)
    snaps_d = []

    def cb_d(epoch, model, loss, acc, eventos):
        if epoch == 0 or (epoch + 1) % args.every == 0 or epoch == args.epochs - 1:
            snaps_d.append({"epoch": epoch, "acc": round(acc, 4), "test": round(accuracy(model, Xte, yte), 4),
                            "params": model.num_params(), "grid": frontier(model, pts),
                            "net": structure(model)})

    hist_d = fit(net, Xtr, ytr, epochs=args.epochs, gardener=jardinero, callback=cb_d)

    # --- MLP con los mismos parámetros finales
    objetivo = net.num_params()
    w = min(range(2, 100), key=lambda k: abs((3 * k + (k + 1) * k + (k + 1) * 2) - objetivo))
    base = mlp([2, w, w, 2], seed=args.seed)
    snaps_m = []

    def cb_m(epoch, model, loss, acc, eventos):
        if epoch == 0 or (epoch + 1) % args.every == 0 or epoch == args.epochs - 1:
            snaps_m.append({"epoch": epoch, "acc": round(acc, 4), "test": round(accuracy(model, Xte, yte), 4),
                            "params": model.num_params(), "grid": frontier(model, pts)})

    hist_m = fit(base, Xtr, ytr, epochs=args.epochs, lr=0.01, callback=cb_m)

    sel = np.random.default_rng(0).permutation(len(Xtr))[:700]
    data = {
        "grid": GRID, "extent": EXTENT, "epochs": args.epochs,
        "points": [[round(float(a), 3), round(float(b), 3), int(c)] for (a, b), c in zip(Xtr[sel], ytr[sel])],
        "dendrita": {"loss": [round(v, 5) for v in hist_d["loss"]], "snaps": snaps_d,
                     "events": hist_d["events"], "hidden": [8, 8]},
        "mlp": {"loss": [round(v, 5) for v in hist_m["loss"]], "snaps": snaps_m, "width": w},
    }
    destino = RAIZ / "demo" / "data.js"
    destino.write_text("window.DENDRITA_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n",
                       encoding="utf-8")
    print(f"Dendrita: test {snaps_d[-1]['test']:.3f} con {snaps_d[-1]['params']} parámetros")
    print(f"MLP {w}x{w}: test {snaps_m[-1]['test']:.3f} con {snaps_m[-1]['params']} parámetros")
    print(f"Eventos: {len(hist_d['events'])}  ->  {destino} ({destino.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
