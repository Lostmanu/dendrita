"""Entrena Dendrita para reconocer dígitos escritos a mano (MNIST), en un solo comando.

Uso:
    python examples/mnist.py
    python examples/mnist.py --epocas 10 --neuronas 32 --ramas 8

La primera vez descarga MNIST (unos 11,6 MB) en la carpeta data/ y comprueba
que los archivos son los oficiales. Las siguientes veces usa esa copia.

La red tiene una capa de neuronas dendríticas en la que cada rama mira solo un
parche de 4×4 píxeles cerca del centro de su neurona, y una capa de salida con
10 neuronas (una por dígito). Aquí las ramas no brotan ni se podan: el
jardinero de Dendrita solo funciona, por ahora, con ramas que ven toda la
entrada.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from dendrita import Linear, Sequential, Tensor, accuracy, fit, no_grad  # noqa: E402
from dendrita.mnist import DEFAULT_DIR, FILES, load_mnist, to_unit  # noqa: E402
from dendrita.receptive import ReceptiveDendriticLayer, local_fields  # noqa: E402

TONOS = " .:-=+*#%@"   # de blanco a negro, para dibujar los dígitos en la terminal
LOTE_EXAMEN = 500      # imágenes por tanda al evaluar: así el examen no dispara la memoria


def decimal(x: float, cifras: int) -> str:
    return f"{x:.{cifras}f}".replace(".", ",")


def pct(x: float) -> str:
    return f"{decimal(100 * x, 1)} %"


def miles(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def dibujo(imagen: np.ndarray) -> list[str]:
    """Una imagen de 28×28 como 14 líneas de texto (cada píxel ocupa 2 caracteres)."""
    pequeña = imagen.reshape(14, 2, 14, 2).mean(axis=(1, 3))
    return ["".join(TONOS[min(9, int(v * 10 / 256))] * 2 for v in fila) for fila in pequeña]


def predecir(red, X: np.ndarray) -> np.ndarray:
    with no_grad():
        return np.concatenate([red(Tensor(to_unit(X[i:i + LOTE_EXAMEN]))).data.argmax(axis=1)
                               for i in range(0, len(X), LOTE_EXAMEN)])


def main():
    ap = argparse.ArgumentParser(description="Entrena Dendrita con dígitos escritos a mano (MNIST).")
    ap.add_argument("--epocas", type=int, default=5, help="pasadas completas por los datos (por defecto 5)")
    ap.add_argument("--neuronas", type=int, default=64, help="neuronas dendríticas (por defecto 64)")
    ap.add_argument("--ramas", type=int, default=16, help="ramas por neurona (por defecto 16)")
    ap.add_argument("--semilla", type=int, default=0, help="cambia el azar del entrenamiento (0 o mayor)")
    args = ap.parse_args()
    if min(args.epocas, args.neuronas, args.ramas) < 1:
        ap.error("--epocas, --neuronas y --ramas tienen que ser al menos 1")
    if args.semilla < 0:
        ap.error("--semilla tiene que ser 0 o mayor")

    if not all((DEFAULT_DIR / nombre).exists() for nombre, _ in FILES.values()):
        print("Descargando MNIST (unos 11,6 MB, solo la primera vez)…")
    try:
        Xtr, ytr, Xte, yte = load_mnist(raw=True, download_if_missing=True)
    except OSError as e:   # sin conexión, error del servidor, tiempo agotado o archivo dañado
        nombres = ", ".join(n for n, _ in FILES.values())
        sys.exit(f"\nNo se pudo descargar MNIST: {e}\n"
                 "Solo hace falta conexión a internet la primera vez. Comprueba la conexión y vuelve a "
                 f"intentarlo, o copia a mano estos cuatro archivos ({nombres}) en {DEFAULT_DIR}")
    print(f"{miles(len(Xtr))} imágenes para entrenar y {miles(len(Xte))} para el examen final, de 28×28 píxeles.")

    rng = np.random.default_rng(args.semilla)
    capa = ReceptiveDendriticLayer(local_fields(args.neuronas, args.ramas, rng=rng), rng=rng)
    red = Sequential(capa, Linear(args.neuronas, 10, rng))
    print(f"Red: {args.neuronas} neuronas con {args.ramas} ramas cada una (cada rama mira un parche de 4×4 "
          f"píxeles) y 10 neuronas de salida: {miles(red.num_params())} parámetros, los números que la red "
          "ajusta al aprender.")
    print(f"Cada época es una pasada completa por las {miles(len(Xtr))} imágenes de entrenamiento. La pérdida "
          "mide cuánto se equivoca la red: cuanto más baja, mejor.")
    print("El acierto medio de la época se va sumando mientras la red aún aprende; el examen se hace al final de "
          "cada época, con imágenes que la red nunca ve al entrenar. Por eso el examen suele salir más alto al "
          "principio.\n")

    inicio = time.time()

    def al_terminar_epoca(epoca, modelo, perdida, acierto, eventos):
        examen = accuracy(modelo, Xte, yte, preprocess=to_unit, batch_size=LOTE_EXAMEN)
        print(f"época {epoca + 1}/{args.epocas}   pérdida {decimal(perdida, 4)}   acierto medio de la época "
              f"{pct(acierto)}   acierto en el examen {pct(examen)}   ({time.time() - inicio:.0f} s)", flush=True)

    fit(red, Xtr, ytr, epochs=args.epocas, lr=2e-3, batch_size=128, seed=args.semilla,
        preprocess=to_unit, callback=al_terminar_epoca)

    pred = predecir(red, Xte)
    print(f"\nAcierto final en el examen: {pct(float((pred == yte).mean()))} "
          f"({miles(int((pred == yte).sum()))} de {miles(len(yte))} dígitos).")
    print("Por dígito:  " + "   ".join(f"{d}: {pct(float((pred[yte == d] == d).mean()))}" for d in range(10)))

    # Unos ejemplos del examen: dos aciertos y, si los hay, un fallo.
    elegir = np.random.default_rng(args.semilla + 1)
    aciertos = np.flatnonzero(pred == yte)
    fallos = np.flatnonzero(pred != yte)
    muestra = list(elegir.choice(aciertos, size=min(2, len(aciertos)), replace=False))
    if len(fallos):
        muestra.append(int(elegir.choice(fallos)))
    dibujos = [dibujo(Xte[i]) for i in muestra]
    print("\nAlgunos dígitos del examen:\n")
    for fila in zip(*dibujos):
        print("    ".join(fila))
    print("    ".join(f"{'era un ' + str(yte[i]) + ', dice ' + str(pred[i]):<28}" for i in muestra))
    print("    ".join(f"{'acierta' if pred[i] == yte[i] else 'falla':<28}" for i in muestra))
    print(f"\nTiempo total: {time.time() - inicio:.0f} s. Prueba otros valores, por ejemplo: "
          "python examples/mnist.py --epocas 10")


if __name__ == "__main__":
    main()
