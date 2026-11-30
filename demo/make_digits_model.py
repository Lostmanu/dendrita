"""Entrena la red de dígitos y la exporta para la página «Dibuja un número».

Genera demo/dibuja/modelo.js con los pesos de la red (para que el navegador la
ejecute sin servidor), unos dígitos del examen para probarla y unas cuantas
predicciones de Python con las que comprobar que el código del navegador da lo
mismo (tests/test_dibuja.py).

Uso:  python demo/make_digits_model.py [--epocas 10] [--semilla 0]

Durante el entrenamiento cada imagen se desplaza al azar hasta 2 píxeles en
cada dirección, para que la red no dependa de que el dígito esté perfectamente
centrado: los dibujos hechos con el ratón nunca lo están del todo.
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

from dendrita import Linear, Sequential, Tensor, accuracy, fit, no_grad  # noqa: E402
from dendrita.mnist import load_mnist, to_unit  # noqa: E402
from dendrita.receptive import ReceptiveDendriticLayer, local_fields  # noqa: E402

PARCHE = 4


def desplazador(rng: np.random.Generator, maximo: int = 2):
    """Preprocesado de entrenamiento: desplaza cada imagen hasta ``maximo`` píxeles."""
    def preparar(lote: np.ndarray) -> np.ndarray:
        n = len(lote)
        imgs = np.pad(lote.reshape(n, 28, 28), ((0, 0), (maximo, maximo), (maximo, maximo)))
        dy = rng.integers(0, 2 * maximo + 1, n)
        dx = rng.integers(0, 2 * maximo + 1, n)
        salida = np.stack([imgs[i, dy[i]:dy[i] + 28, dx[i]:dx[i] + 28] for i in range(n)])
        return to_unit(salida.reshape(n, 784))
    return preparar


def esquinas(capa: ReceptiveDendriticLayer) -> list[int]:
    """Esquina superior izquierda (fila, columna) del parche de cada rama, comprobando que lo es."""
    K, B, F = capa.fields.shape
    assert F == PARCHE * PARCHE, "la exportación supone parches de 4×4"
    dy, dx = np.meshgrid(np.arange(PARCHE), np.arange(PARCHE), indexing="ij")
    salida = []
    for k in range(K):
        for b in range(B):
            y0, x0 = divmod(int(capa.fields[k, b, 0]), 28)
            esperado = ((y0 + dy) * 28 + (x0 + dx)).ravel()
            assert np.array_equal(capa.fields[k, b], esperado), "una rama no mira un parche contiguo"
            salida += [y0, x0]
    return salida


def redondear(a: np.ndarray, cifras: int = 5) -> list[float]:
    return [round(float(v), cifras) for v in np.asarray(a).ravel()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epocas", type=int, default=10)
    ap.add_argument("--neuronas", type=int, default=64)
    ap.add_argument("--ramas", type=int, default=16)
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()

    Xtr, ytr, Xte, yte = load_mnist(raw=True, download_if_missing=True)
    rng = np.random.default_rng(args.semilla)
    capa = ReceptiveDendriticLayer(local_fields(args.neuronas, args.ramas, field=PARCHE, rng=rng), rng=rng)
    salida = Linear(args.neuronas, 10, rng)
    red = Sequential(capa, salida)

    def informar(epoca, modelo, perdida, acierto, eventos):
        examen = accuracy(modelo, Xte, yte, preprocess=to_unit, batch_size=500)
        print(f"época {epoca + 1}/{args.epocas}  pérdida {perdida:.4f}  examen {examen:.4f}", flush=True)

    fit(red, Xtr, ytr, epochs=args.epocas, lr=2e-3, batch_size=128, seed=args.semilla,
        preprocess=desplazador(np.random.default_rng(args.semilla + 7)), callback=informar)
    examen = accuracy(red, Xte, yte, preprocess=to_unit, batch_size=500)

    pesos = {
        "W": redondear(capa.W.data), "c": redondear(capa.c.data), "g": redondear(capa.g.data),
        "mask": [int(v) for v in capa.mask.ravel()], "b": redondear(capa.b.data),
        "Wout": redondear(salida.W.data), "bout": redondear(salida.b.data),
    }

    # Comprobación: predicciones de Python con los MISMOS pesos redondeados que usará el navegador.
    def probabilidades(x: np.ndarray) -> np.ndarray:
        W = np.array(pesos["W"]).reshape(capa.W.shape)
        c = np.array(pesos["c"]).reshape(capa.c.shape)
        g = np.array(pesos["g"]).reshape(capa.g.shape) * np.array(pesos["mask"]).reshape(capa.g.shape)
        h = np.maximum(0.0, np.einsum("nkbf,kbf->nkb", x[:, capa.fields], W) + c)
        soma = np.maximum(0.0, (h * g).sum(axis=2) + np.array(pesos["b"]))
        z = soma @ np.array(pesos["Wout"]).reshape(salida.W.shape) + np.array(pesos["bout"])
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    elegir = np.random.default_rng(args.semilla + 1)
    muestras = elegir.choice(len(Xte), 60, replace=False)
    comprobar = muestras[:8]
    p_check = probabilidades(to_unit(Xte[comprobar]))
    with no_grad():   # y la red original, para medir cuánto cambia al redondear
        z = red(Tensor(to_unit(Xte[comprobar]))).data
    z -= z.max(axis=1, keepdims=True)
    p_orig = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)

    b64 = lambda img: base64.b64encode(img.astype(np.uint8).tobytes()).decode("ascii")  # noqa: E731
    datos = {
        "neuronas": args.neuronas, "ramas": args.ramas, "parche": PARCHE,
        "epocas": args.epocas, "acierto_examen": round(float(examen), 4),
        "esquinas": esquinas(capa), **pesos,
        "ejemplos": [{"etiqueta": int(yte[i]), "pixeles": b64(Xte[i])} for i in muestras],
        "comprobacion": [{"pixeles": b64(Xte[i]), "probabilidades": redondear(p, 6)}
                         for i, p in zip(comprobar, p_check)],
    }
    destino = RAIZ / "demo" / "dibuja" / "modelo.js"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("window.DENDRITA_DIGITOS = " + json.dumps(datos, separators=(",", ":")) + ";\n",
                       encoding="utf-8")
    print(f"\nAcierto en el examen: {examen:.4f}")
    print(f"Diferencia máxima al redondear los pesos: {np.abs(p_check - p_orig).max():.2e}")
    print(f"Guardado en {destino} ({destino.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
