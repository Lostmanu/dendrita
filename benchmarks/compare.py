"""Benchmark justo: Dendrita contra una red clásica con el MISMO número de parámetros.

Para cada tarea y semilla:

1. **Dendrita (crece)**: empieza con 1 rama por neurona y el Jardinero decide
   dónde brotan y se podan ramas.
2. **MLP igualado**: perceptrón clásico de dos capas ocultas cuya anchura se
   elige para tener los mismos parámetros que la Dendrita final.
3. **Estructura fija** (ablación): la misma forma final de la Dendrita (mismas
   ramas por neurona) pero entrenada desde cero, sin crecer. Sirve para saber
   si lo que ayuda es la arquitectura o el propio proceso de crecimiento.

Uso:  python benchmarks/compare.py [--seeds 5] [--epochs 3000] [--combine sum|prod]
Escribe benchmarks/results_<combine>.md y benchmarks/results_<combine>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from dendrita import Adam, Gardener, accuracy, dendritic_net, fit, mlp  # noqa: E402
from dendrita.data import checkerboard, circles, spirals, train_test_split  # noqa: E402

TASKS = {
    "Espirales (3 vueltas)": lambda s: spirals(1500, classes=2, turns=3.0, noise=0.08, seed=s),
    "Espirales (3 clases)": lambda s: spirals(1500, classes=3, turns=2.0, noise=0.10, seed=s),
    "Tablero 6×6": lambda s: checkerboard(1500, tiles=6, seed=s),
    "Anillos (5)": lambda s: circles(1500, rings=5, noise=0.04, seed=s),
}
HIDDEN = [8, 8]
LR = 0.01


def mlp_params(w: int, c: int) -> int:
    return 3 * w + (w + 1) * w + (w + 1) * c


def matched_width(target: int, c: int) -> int:
    return min(range(2, 200), key=lambda w: abs(mlp_params(w, c) - target))


def run_one(task: str, seed: int, epochs: int, combine: str = "sum") -> dict:
    X, y = TASKS[task](100 + seed)
    Xtr, ytr, Xte, yte = train_test_split(X, y, seed=seed)
    c = int(y.max()) + 1
    out = {"task": task, "seed": seed}

    # 1) Dendrita que crece
    net = dendritic_net([2, *HIDDEN, c], combine=combine, seed=seed)
    opt = Adam(net.parameters(), lr=LR)
    jardinero = Gardener(net, opt, patience=40, sprouts=2, seed=seed)
    t = time.time()
    fit(net, Xtr, ytr, epochs=epochs, gardener=jardinero)
    out["grow"] = {"acc": accuracy(net, Xte, yte), "params": net.num_params(), "time": time.time() - t,
                   "sprouts": sum(e.kind == "sprout" for e in jardinero.history),
                   "prunes": sum(e.kind == "prune" for e in jardinero.history),
                   "branches": [layer.active_branches().tolist() for layer in net.dendritic_layers()]}
    estructura = [layer.mask.copy() for layer in net.dendritic_layers()]

    # 2) MLP con los mismos parámetros
    w = matched_width(out["grow"]["params"], c)
    base = mlp([2, w, w, c], seed=seed)
    t = time.time()
    fit(base, Xtr, ytr, epochs=epochs, lr=LR)
    out["mlp"] = {"acc": accuracy(base, Xte, yte), "params": base.num_params(), "width": w,
                  "time": time.time() - t}

    # 3) Misma estructura final, entrenada desde cero sin crecer
    cap = max(m.shape[1] for m in estructura)
    fija = dendritic_net([2, *HIDDEN, c], branches=cap, combine=combine, seed=seed + 1000)
    for layer, mascara in zip(fija.dendritic_layers(), estructura):
        for j, slot in zip(*np.nonzero(np.pad(mascara, ((0, 0), (0, cap - mascara.shape[1]))) == 0)):
            layer.prune(int(j), int(slot))
    t = time.time()
    fit(fija, Xtr, ytr, epochs=epochs, lr=LR)
    out["fixed"] = {"acc": accuracy(fija, Xte, yte), "params": fija.num_params(), "time": time.time() - t}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--combine", choices=["sum", "prod"], default="sum")

    ap.add_argument("--from-json", action="store_true",
                    help="no entrena: vuelve a escribir el informe desde results_<combine>.json")
    args = ap.parse_args()
    destino = RAIZ / "benchmarks" / f"results_{args.combine}"

    if args.from_json:
        resultados = json.loads(destino.with_suffix(".json").read_text(encoding="utf-8"))["runs"]
    else:
        trabajos = [(t, s, args.epochs, args.combine) for t in TASKS for s in range(args.seeds)]
        with ProcessPoolExecutor() as pool:
            resultados = list(pool.map(run_one, *zip(*trabajos)))
    seeds = len({r["seed"] for r in resultados})

    filas = summarize(resultados)
    texto = render(filas, resultados, args.combine, seeds, args.epochs)
    print(texto)
    destino.with_suffix(".md").write_text(texto + "\n", encoding="utf-8")
    destino.with_suffix(".json").write_text(
        json.dumps({"summary": filas, "runs": resultados}, indent=1, ensure_ascii=False), encoding="utf-8")


def summarize(resultados: list[dict]) -> list[dict]:
    filas = []
    for task in TASKS:
        rs = [r for r in resultados if r["task"] == task]
        fila = {"task": task}
        for k in ("grow", "mlp", "fixed"):
            accs = np.array([r[k]["acc"] for r in rs])
            fila[k] = {"acc_mean": accs.mean(), "acc_std": accs.std(),
                       "params": float(np.mean([r[k]["params"] for r in rs]))}
        fila["wins"] = int(sum(r["grow"]["acc"] > r["mlp"]["acc"] for r in rs))
        fila["ties"] = int(sum(r["grow"]["acc"] == r["mlp"]["acc"] for r in rs))
        fila["grow_beats_fixed"] = int(sum(r["grow"]["acc"] > r["fixed"]["acc"] for r in rs))
        fila["n"] = len(rs)
        filas.append(fila)
    return filas


def render(filas, resultados, combine: str, seeds: int, epochs: int) -> str:
    def f(d):
        return f"{100 * d['acc_mean']:.1f} ± {100 * d['acc_std']:.1f} %"

    def p(v):
        return f"{100 * v:.1f} %"

    soma = "aditivo" if combine == "sum" else "multiplicativo"
    lineas = [
        f"### Soma {soma} · {seeds} semillas · {epochs} épocas · acierto en test (media ± desviación)\n",
        "| Tarea | Dendrita (crece) | MLP, mismos parámetros | Misma estructura, sin crecer "
        "| Parámetros (Dendrita / MLP) | Dendrita > MLP | Crecer > sin crecer |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in filas:
        lineas.append(f"| {r['task']} | {f(r['grow'])} | {f(r['mlp'])} | {f(r['fixed'])} | "
                      f"{r['grow']['params']:.0f} / {r['mlp']['params']:.0f} | "
                      f"{r['wins']} de {r['n']} | {r['grow_beats_fixed']} de {r['n']} |")
    lineas += [
        "", "<details><summary>Resultados por semilla</summary>\n",
        "| Tarea | Semilla | Dendrita (crece) | MLP, mismos parámetros | Sin crecer "
        "| Parámetros (Dendrita / MLP) | Brotes / podas | Ramas por neurona al final |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(resultados, key=lambda r: (list(TASKS).index(r["task"]), r["seed"])):
        g, m, x = r["grow"], r["mlp"], r["fixed"]
        ramas = " · ".join("-".join(map(str, capa)) for capa in g["branches"])
        lineas.append(f"| {r['task']} | {r['seed']} | {p(g['acc'])} | {p(m['acc'])} (ancho {m['width']}) | "
                      f"{p(x['acc'])} | {g['params']} / {m['params']} | {g['sprouts']} / {g['prunes']} | {ramas} |")
    lineas.append("\n</details>")
    return "\n".join(lineas)


if __name__ == "__main__":
    main()
