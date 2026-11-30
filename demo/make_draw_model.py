"""Entrena una red para la página «Dibuja» y la exporta para el navegador.

    python demo/make_draw_model.py                      # dígitos (MNIST)  → demo/dibuja/modelo.js
    python demo/make_draw_model.py --conjunto letras    # letras (EMNIST)  → demo/dibuja/modelo_letras.js
    python demo/make_draw_model.py --conjunto letras --validacion   # solo mide, no exporta

El archivo exportado lleva los pesos (para que el navegador ejecute la red sin
servidor), cómo hay que preparar los dibujos para parecerse a los datos de
entrenamiento, unos ejemplos del examen y unas predicciones de Python con las
que tests/test_dibuja.py comprueba que el navegador calcula lo mismo.

Durante el entrenamiento cada imagen se desplaza al azar hasta 2 píxeles, para
que la red no dependa de un centrado perfecto: los dibujos con el ratón nunca
lo están del todo.

Con --validacion se aparta al azar (con semilla fija) un 10 % de los datos de
entrenamiento y se mide ahí: sirve para elegir el tamaño de la red sin tocar el
examen final. Sin --neuronas, --ramas ni --epocas se usan los valores de la red
publicada en la página (dígitos: 64 × 16 y 10 épocas; letras: 128 × 24 y 12).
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
CONJUNTOS = {
    # caja y centrado: cómo están preparadas las imágenes del conjunto (medido en sus datos)
    # neuronas, ramas y épocas por defecto: las de la red publicada en la página
    "digitos": {"archivo": "modelo.js", "caja": 20, "centrar": "masa", "nombre": "MNIST",
                "neuronas": 64, "ramas": 16, "epocas": 10},
    "letras": {"archivo": "modelo_letras.js", "caja": 24, "centrar": "caja", "nombre": "EMNIST",
               "neuronas": 128, "ramas": 24, "epocas": 12},
}


def cargar(conjunto: str):
    if conjunto == "digitos":
        Xtr, ytr, Xte, yte = load_mnist(raw=True, download_if_missing=True)
        return Xtr, ytr, Xte, yte, [str(d) for d in range(10)]
    from dendrita.emnist import load_emnist
    return load_emnist("letters", raw=True, download_if_missing=True)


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
    ap.add_argument("--conjunto", choices=list(CONJUNTOS), default="digitos")
    ap.add_argument("--epocas", type=int, default=None)
    ap.add_argument("--neuronas", type=int, default=None)
    ap.add_argument("--ramas", type=int, default=None)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--validacion", action="store_true", help="mide en un 10 %% apartado y no exporta")
    args = ap.parse_args()
    cfg = CONJUNTOS[args.conjunto]
    for k in ("epocas", "neuronas", "ramas"):
        if getattr(args, k) is None:
            setattr(args, k, cfg[k])

    Xtr, ytr, Xte, yte, etiquetas = cargar(args.conjunto)
    if args.validacion:   # el examen final no se toca: se mide en un trozo apartado del entrenamiento
        orden = np.random.default_rng(1234).permutation(len(Xtr))
        corte = int(0.9 * len(Xtr))
        Xtr, ytr, Xte, yte = Xtr[orden[:corte]], ytr[orden[:corte]], Xtr[orden[corte:]], ytr[orden[corte:]]
    nombre_eval = "validación" if args.validacion else "examen"

    rng = np.random.default_rng(args.semilla)
    capa = ReceptiveDendriticLayer(local_fields(args.neuronas, args.ramas, field=PARCHE, rng=rng), rng=rng)
    salida = Linear(args.neuronas, len(etiquetas), rng)
    red = Sequential(capa, salida)
    print(f"{args.conjunto}: {len(Xtr)} imágenes de entrenamiento, {len(etiquetas)} clases, "
          f"{args.neuronas}×{args.ramas} ramas, {red.num_params()} parámetros", flush=True)

    def informar(epoca, modelo, perdida, acierto, eventos):
        ev = accuracy(modelo, Xte, yte, preprocess=to_unit, batch_size=500)
        print(f"época {epoca + 1}/{args.epocas}  pérdida {perdida:.4f}  {nombre_eval} {ev:.4f}", flush=True)

    fit(red, Xtr, ytr, epochs=args.epocas, lr=2e-3, batch_size=128, seed=args.semilla,
        preprocess=desplazador(np.random.default_rng(args.semilla + 7)), callback=informar)
    final = accuracy(red, Xte, yte, preprocess=to_unit, batch_size=500)
    print(f"\nAcierto en {nombre_eval}: {final:.4f}")
    if args.validacion:
        return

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

    # Qué clases confunde más (en el examen), para explicar sus fallos con datos en la página.
    with no_grad():
        pred = np.concatenate([red(Tensor(to_unit(Xte[i:i + 500]))).data.argmax(axis=1)
                               for i in range(0, len(Xte), 500)])
    L = len(etiquetas)
    conf = np.zeros((L, L), dtype=int)
    np.add.at(conf, (yte, pred), 1)
    pares = sorted(((conf[i, j] + conf[j, i], i, j) for i in range(L) for j in range(i + 1, L)), reverse=True)
    confusiones = [[etiquetas[i], etiquetas[j], int(n)] for n, i, j in pares[:4] if n > 0]
    print("Pares que más confunde:", ", ".join(f"{a}/{b} ({n})" for a, b, n in confusiones))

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
        "conjunto": args.conjunto, "nombre_conjunto": cfg["nombre"], "etiquetas": etiquetas,
        "imagenes_entrenamiento": int(len(Xtr)), "imagenes_examen": int(len(Xte)),
        "preparacion": {"caja": cfg["caja"], "centrar": cfg["centrar"]},
        "neuronas": args.neuronas, "ramas": args.ramas, "parche": PARCHE,
        "epocas": args.epocas, "acierto_examen": round(float(final), 4), "confusiones": confusiones,
        "esquinas": esquinas(capa), **pesos,
        "ejemplos": [{"etiqueta": int(yte[i]), "pixeles": b64(Xte[i])} for i in muestras],
        "comprobacion": [{"pixeles": b64(Xte[i]), "probabilidades": redondear(p, 6)}
                         for i, p in zip(comprobar, p_check)],
    }
    variable = "DENDRITA_DIGITOS" if args.conjunto == "digitos" else "DENDRITA_LETRAS"
    destino = RAIZ / "demo" / "dibuja" / cfg["archivo"]
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(f"window.{variable} = " + json.dumps(datos, separators=(",", ":"), ensure_ascii=False)
                       + ";\n", encoding="utf-8")
    print(f"Diferencia máxima al redondear los pesos: {np.abs(p_check - p_orig).max():.2e}")
    print(f"Guardado en {destino} ({destino.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
