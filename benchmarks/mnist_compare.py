"""v0.2 · MNIST: ¿ayudan las dendritas cuando cada rama ve solo un trozo de la imagen?

Cuatro modelos con (casi) el mismo número de parámetros, a dos tamaños:

1. **Dendrítica, campos locales**: K neuronas × B ramas; cada rama ve un parche de
   4×4 píxeles cerca del centro de su neurona.
2. **Dendrítica, píxeles al azar**: idéntica, pero cada rama ve 16 píxeles al azar.
   Separa «estructura local» de «simple dispersión».
3. **MLP denso**: 784 → H → 10, con H elegido para igualar parámetros.
4. **MLP disperso**: 784 → U → 10, donde cada unidad oculta ve 16 píxeles al azar.
   Es el control que Chavlis y Poirazi (2025) señalan como el más exigente.

Todos: Adam (tasa 0,002), lotes de 128, 10 épocas, sin ajuste a medida. Se informa
del acierto sobre las 10 000 imágenes de test, que no se usan para nada más.

Uso:  python benchmarks/mnist_compare.py [--seeds 3] [--epochs 10] [--workers 4]
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # un hilo por proceso: corremos varios a la vez

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from dendrita import Activation, Linear, Sequential, accuracy, fit, mlp  # noqa: E402
from dendrita.mnist import load_mnist, to_unit  # noqa: E402
from dendrita.receptive import (ReceptiveDendriticLayer, SparseLinear, local_fields,  # noqa: E402
                                random_fields, sparse_fields)

BUDGETS = {"pequeño": (32, 8), "mediano": (64, 16)}
MODELS = ["dend_local", "dend_random", "mlp_dense", "mlp_sparse", "mlp_sparse_local"]
NAMES = {
    "dend_local": "Dendrítica, parches 4×4",
    "dend_random": "Dendrítica, píxeles al azar",
    "mlp_dense": "MLP denso",
    "mlp_sparse": "MLP disperso, píxeles al azar",
    "mlp_sparse_local": "MLP disperso, parches 4×4",
}
LR, BATCH, FAN_IN = 2e-3, 128, 16


def build(model: str, K: int, B: int, seed: int):
    rng = np.random.default_rng(seed)
    objetivo = K * B * (FAN_IN + 2) + K + 10 * K + 10       # parámetros de la dendrítica
    if model == "dend_local":
        return Sequential(ReceptiveDendriticLayer(local_fields(K, B, rng=rng), rng=rng), Linear(K, 10, rng))
    if model == "dend_random":
        return Sequential(ReceptiveDendriticLayer(random_fields(K, B, fan_in=FAN_IN, rng=rng), rng=rng),
                          Linear(K, 10, rng))
    if model == "mlp_dense":
        H = max(1, round((objetivo - 10) / (784 + 1 + 10)))
        return mlp([784, H, 10], act="relu", seed=seed)
    if model in ("mlp_sparse", "mlp_sparse_local"):
        U = round((objetivo - 10) / (FAN_IN + 1 + 10))
        if model == "mlp_sparse":
            campos = sparse_fields(U, fan_in=FAN_IN, rng=rng)
        else:  # cada unidad ve un parche 4×4, colocado igual que las ramas dendríticas
            campos = local_fields(U, 1, rng=rng).reshape(U, FAN_IN)
        return Sequential(SparseLinear(campos, rng), Activation("relu"), Linear(U, 10, rng))
    raise ValueError(model)


def run_one(budget: str, model: str, seed: int, epochs: int) -> dict:
    Xtr, ytr, Xte, yte = load_mnist(raw=True)
    K, B = BUDGETS[budget]
    net = build(model, K, B, seed)
    t = time.time()
    hist = fit(net, Xtr, ytr, epochs=epochs, lr=LR, batch_size=BATCH, seed=seed, preprocess=to_unit)
    return {"budget": budget, "model": model, "seed": seed, "params": net.num_params(),
            "test_acc": accuracy(net, Xte, yte, preprocess=to_unit), "train_acc": hist["acc"][-1],
            "loss": hist["loss"], "time": time.time() - t}


def render(runs: list[dict], seeds: int, epochs: int) -> str:
    lineas = [f"### MNIST · {seeds} semillas · {epochs} épocas · acierto en test (media ± desviación)\n",
              "| Tamaño | Modelo | Parámetros | Acierto en test | Acierto en entrenamiento |",
              "|---|---|---|---|---|"]
    resumen = []
    for budget in BUDGETS:
        for model in MODELS:
            rs = [r for r in runs if r["budget"] == budget and r["model"] == model]
            te = np.array([r["test_acc"] for r in rs])
            tr = np.array([r["train_acc"] for r in rs])
            resumen.append({"budget": budget, "model": model, "params": rs[0]["params"],
                            "test_mean": te.mean(), "test_std": te.std(), "train_mean": tr.mean()})
            params = f"{rs[0]['params']:,}".replace(",", ".")
            lineas.append(f"| {budget} | {NAMES[model]} | {params} | "
                          f"{100 * te.mean():.2f} ± {100 * te.std():.2f} % | {100 * tr.mean():.2f} % |")
    lineas += ["", "<details><summary>Resultados por semilla</summary>\n",
               "| Tamaño | Modelo | Semilla | Acierto en test | Tiempo |", "|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: (list(BUDGETS).index(r["budget"]), MODELS.index(r["model"]), r["seed"])):
        lineas.append(f"| {r['budget']} | {NAMES[r['model']]} | {r['seed']} | {100 * r['test_acc']:.2f} % | "
                      f"{r['time']:.0f} s |")
    lineas.append("\n</details>")
    return "\n".join(lineas), resumen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", choices=MODELS,
                    help="ejecuta solo estos modelos y los mezcla con results_mnist.json")
    args = ap.parse_args()
    load_mnist(raw=True, download_if_missing=True)
    modelos = args.only or MODELS
    previo = RAIZ / "benchmarks" / "results_mnist.json"
    runs = []
    if args.only and previo.exists():
        runs = [r for r in json.loads(previo.read_text(encoding="utf-8"))["runs"] if r["model"] not in modelos]

    trabajos = [(b, m, s, args.epochs) for b in BUDGETS for m in modelos for s in range(args.seeds)]
    trabajos.sort(key=lambda t: -BUDGETS[t[0]][0] * (t[1] != "mlp_dense"))  # los lentos primero
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs += list(pool.map(run_one, *zip(*trabajos)))

    texto, resumen = render(runs, args.seeds, args.epochs)
    print(texto)
    (RAIZ / "benchmarks" / "results_mnist.md").write_text(texto + "\n", encoding="utf-8")
    (RAIZ / "benchmarks" / "results_mnist.json").write_text(
        json.dumps({"summary": resumen, "runs": runs}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
