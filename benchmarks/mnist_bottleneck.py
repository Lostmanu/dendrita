"""v0.2 · último control: ¿pierde la dendrítica por el cuello de botella del soma?

En ``mnist_compare.py`` la red dendrítica resume todas sus ramas en solo K somas
antes de la capa de salida, mientras que el MLP disperso entrega muchas más
activaciones al clasificador (184 o 709). Aquí se comparan ambas arquitecturas con
el MISMO número de unidades antes de la salida (K y 2K), con un presupuesto de
parámetros lo más parecido posible:

- **Dendrítica, K somas**: las ramas (parches 4×4) se reparten entre K somas para
  quedarse en el presupuesto (con 2K somas, cada uno tiene la mitad de ramas).
- **MLP disperso, K unidades**: la unidad j ve exactamente los mismos píxeles que
  la neurona dendrítica j (la unión de sus parches), pero sin dendritas.
- **Referencia**: el MLP disperso de ``mnist_compare.py`` (una unidad por parche).

Criterio fijado antes de ejecutar: si al pasar de K a 2K la dendrítica mejora más
que el MLP en todas las semillas, el cuello de botella gana peso como explicación
(y entonces se repite con el presupuesto mediano). Si no, se cierra la v0.2.

Uso:  python benchmarks/mnist_bottleneck.py [--budget pequeño|mediano] [--seeds 3]
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmarks"))

from dendrita import Activation, Linear, Sequential, accuracy, fit  # noqa: E402
from dendrita.mnist import load_mnist, to_unit  # noqa: E402
from dendrita.receptive import (ReceptiveDendriticLayer, SparseLinear, local_fields,  # noqa: E402
                                union_fields)
from mnist_compare import BATCH, BUDGETS, LR, build  # noqa: E402

PRESUPUESTO = {"pequeño": 4970, "mediano": 19146}   # parámetros de la dendrítica en mnist_compare.py


def dendritic(K: int, budget: int, seed: int):
    rng = np.random.default_rng(seed)
    ramas = round((budget - K - (10 * K + 10)) / 18)
    B = -(-ramas // K)
    layer = ReceptiveDendriticLayer(local_fields(K, B, rng=rng), rng=rng)
    sobran = K * B - ramas
    if sobran:
        for j in rng.choice(K, sobran, replace=False):
            layer.prune(int(j), B - 1)
    return Sequential(layer, Linear(K, 10, rng)), layer


def sparse_mlp(K: int, budget: int, seed: int, match_budget: bool = False):
    """MLP disperso con K unidades; la unidad j ve los píxeles de la neurona j.

    Con ``match_budget`` se le añaden parches 4×4 cercanos hasta tener tantos
    pesos como parámetros tiene la neurona dendrítica j (ramas × 18), así que el
    total coincide exactamente con el de la dendrítica.
    """
    _, layer = dendritic(K, budget, seed)
    rng = np.random.default_rng(seed + 500)
    if not match_budget:
        campos, validos = union_fields(layer.fields, layer.mask)
    else:
        uniones = []
        for j in range(K):
            vivas = layer.mask[j].astype(bool)
            pix = list(np.unique(layer.fields[j][vivas]))
            objetivo = int(vivas.sum()) * (layer.fan_in + 2)
            cy, cx = np.mean(np.divmod(np.array(pix), 28), axis=1).round().astype(int)
            radio, intentos = 5, 0
            while len(pix) < objetivo:
                intentos += 1
                if intentos % 50 == 0:      # zona agotada (p. ej. cerca del borde): ampliarla
                    radio += 2
                y0 = int(np.clip(cy + rng.integers(-radio, radio + 1) - 2, 0, 24))
                x0 = int(np.clip(cx + rng.integers(-radio, radio + 1) - 2, 0, 24))
                nuevos = [p for p in ((y0 + dy) * 28 + x0 + dx for dy in range(4) for dx in range(4))
                          if p not in pix]
                rng.shuffle(nuevos)
                pix += nuevos[: objetivo - len(pix)]
            uniones.append(np.array(pix))
        F = max(len(u) for u in uniones)
        campos = np.zeros((K, F), dtype=np.int64)
        validos = np.zeros((K, F))
        for j, u in enumerate(uniones):
            campos[j, :len(u)], validos[j, :len(u)] = u, 1.0
    return Sequential(SparseLinear(campos, rng, valid=validos), Activation("relu"), Linear(K, 10, rng))


def run_one(budget: str, model: str, K: int, seed: int, epochs: int) -> dict:
    Xtr, ytr, Xte, yte = load_mnist(raw=True)
    if model == "dend":
        net = dendritic(K, PRESUPUESTO[budget], seed)[0]
    elif model == "mlp":
        net = sparse_mlp(K, PRESUPUESTO[budget], seed)
    elif model == "mlpb":
        net = sparse_mlp(K, PRESUPUESTO[budget], seed, match_budget=True)
    else:
        net = build("mlp_sparse_local", *BUDGETS[budget], seed)
    t = time.time()
    fit(net, Xtr, ytr, epochs=epochs, lr=LR, batch_size=BATCH, seed=seed, preprocess=to_unit)
    return {"budget": budget, "model": model, "K": K, "seed": seed, "params": net.num_params(),
            "test_acc": accuracy(net, Xte, yte, preprocess=to_unit), "time": time.time() - t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", choices=list(PRESUPUESTO), default="pequeño")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    K1 = BUDGETS[args.budget][0]
    K2 = 2 * K1
    load_mnist(raw=True, download_if_missing=True)   # descarga una sola vez, antes de repartir el trabajo

    trabajos = [(args.budget, m, K, s, args.epochs) for s in range(args.seeds)
                for m, K in (("dend", K1), ("dend", K2), ("mlp", K1), ("mlp", K2),
                             ("mlpb", K1), ("mlpb", K2), ("ref", 0))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runs = list(pool.map(run_one, *zip(*trabajos)))

    def acc(model, K, s):
        return next(r["test_acc"] for r in runs if r["model"] == model and r["K"] == K and r["seed"] == s)

    def params(model, K):
        return next(r["params"] for r in runs if r["model"] == model and r["K"] == K)

    filas = [("Dendrítica", "dend", K1), ("Dendrítica", "dend", K2),
             ("MLP disperso, mismos píxeles por unidad", "mlp", K1),
             ("MLP disperso, mismos píxeles por unidad", "mlp", K2),
             ("MLP disperso, mismo presupuesto por unidad", "mlpb", K1),
             ("MLP disperso, mismo presupuesto por unidad", "mlpb", K2),
             ("Referencia: MLP disperso, una unidad por parche", "ref", 0)]
    semillas = range(args.seeds)
    lineas = [f"### Cuello de botella · presupuesto {args.budget} · {args.seeds} semillas · {args.epochs} épocas\n",
              "| Modelo | Unidades antes de la salida | Parámetros | Acierto en test |", "|---|---|---|---|"]
    for nombre, m, K in filas:
        a = np.array([acc(m, K, s) for s in semillas])
        unidades = K if m != "ref" else round((PRESUPUESTO[args.budget] - 10) / 27)
        lineas.append(f"| {nombre} | {unidades} | {params(m, K)} | {100 * a.mean():.2f} ± {100 * a.std():.2f} % |")

    lineas += ["", f"Mejora al pasar de {K1} a {K2} unidades antes de la salida, por semilla "
                   "(puntos porcentuales de acierto en test):\n",
               "| Semilla | Dendrítica | MLP, mismos píxeles | MLP, mismo presupuesto | "
               "¿Mejora más la dendrítica que ambos MLP? | Referencia |", "|---|---|---|---|---|---|"]
    cumple = {"mlp": [], "mlpb": []}
    for s in semillas:
        mejora = {m: acc(m, K2, s) - acc(m, K1, s) for m in ("dend", "mlp", "mlpb")}
        for m in cumple:
            cumple[m].append(mejora["dend"] > mejora[m])
        ok = cumple["mlp"][-1] and cumple["mlpb"][-1]
        lineas.append(f"| {s} | {100 * acc('dend', K1, s):.2f} → {100 * acc('dend', K2, s):.2f} % "
                      f"({100 * mejora['dend']:+.2f}) | {100 * mejora['mlp']:+.2f} | {100 * mejora['mlpb']:+.2f} | "
                      f"{'sí' if ok else 'no'} | {100 * acc('ref', 0, s):.2f} % |")
    n = len(semillas)
    criterio = all(cumple["mlp"]) and all(cumple["mlpb"])
    veredicto = (f"La dendrítica mejora más que el MLP con los mismos píxeles en {sum(cumple['mlp'])} de {n} semillas "
                 f"y más que el MLP con el mismo presupuesto en {sum(cumple['mlpb'])} de {n}. ")
    veredicto += ("**Se cumple el criterio**: el cuello de botella gana peso como explicación." if criterio else
                  "**No se cumple el criterio**: el cuello de botella no explica la desventaja de forma consistente.")
    lineas += ["", veredicto]
    texto = "\n".join(lineas)
    destino = RAIZ / "benchmarks" / f"results_mnist_bottleneck_{'small' if args.budget == 'pequeño' else 'medium'}"
    destino.with_suffix(".md").write_text(texto + "\n", encoding="utf-8")
    destino.with_suffix(".json").write_text(json.dumps({"runs": runs, "criterion_met": criterio},
                                                       indent=1, ensure_ascii=False), encoding="utf-8")
    # Se imprime después de guardar y sin «→», que no existe en la codificación de la consola de Windows
    # cuando la salida va a un archivo: así un fallo al imprimir nunca hace perder los resultados.
    print(texto.replace("→", "->"))


if __name__ == "__main__":
    main()
