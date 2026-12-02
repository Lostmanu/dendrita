"""Cargador de MNIST (formato IDX original), sin dependencias aparte de NumPy.

Los archivos no vienen con el repositorio. ``load_mnist(download_if_missing=True)`` los baja
del espejo público de PyTorch y comprueba su MD5 antes de usarlos.
"""
from __future__ import annotations

import gzip
import hashlib
import shutil
import urllib.request
from pathlib import Path

import numpy as np

MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
}
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "mnist"


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def download(directory: Path = DEFAULT_DIR, timeout: float = 60.0) -> None:
    """Baja los archivos que falten o estén dañados.

    Cada archivo se escribe primero como ``.part`` y solo recibe su nombre final si
    su MD5 es el oficial, así que una descarga cortada nunca deja un archivo roto.
    Los fallos de red (sin conexión, error HTTP, tiempo agotado) y un MD5
    incorrecto se lanzan como ``OSError``.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for nombre, md5 in FILES.values():
        destino = directory / nombre
        if destino.exists() and _md5(destino) == md5:
            continue
        print(f"descargando {nombre}…")
        parcial = destino.with_name(nombre + ".part")
        try:
            with urllib.request.urlopen(MIRROR + nombre, timeout=timeout) as respuesta, open(parcial, "wb") as f:
                shutil.copyfileobj(respuesta, f)
            if _md5(parcial) != md5:
                raise OSError(f"MD5 incorrecto en {nombre}: descarga corrupta")
            parcial.replace(destino)
        finally:
            if parcial.exists():
                parcial.unlink()


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        datos = f.read()
    ndim = datos[3]
    forma = tuple(int.from_bytes(datos[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(datos, dtype=np.uint8, offset=4 + 4 * ndim).reshape(forma)


def to_unit(x: np.ndarray) -> np.ndarray:
    """Bytes 0–255 → reales en [0, 1] (para usar como ``preprocess`` de ``fit``)."""
    return x.astype(np.float64) * (1.0 / 255.0)


def load_mnist(directory: Path | str = DEFAULT_DIR, download_if_missing: bool = False, raw: bool = False):
    """Devuelve ``(X_train, y_train, X_test, y_test)`` con imágenes aplanadas.

    Por defecto en [0, 1] como float64 (≈ 440 MB). Con ``raw=True`` se quedan
    como bytes (≈ 55 MB) y se convierten lote a lote con ``to_unit``.
    """
    directory = Path(directory)
    faltan = [n for n, _ in FILES.values() if not (directory / n).exists()]
    if faltan:
        if not download_if_missing:
            raise FileNotFoundError(
                f"Faltan archivos de MNIST en {directory}. Usa load_mnist(download_if_missing=True).")
        download(directory)
    leer = {k: _read_idx(directory / n) for k, (n, _) in FILES.items()}
    Xtr = leer["train_images"].reshape(-1, 784).copy()
    Xte = leer["test_images"].reshape(-1, 784).copy()
    if not raw:
        Xtr, Xte = to_unit(Xtr), to_unit(Xte)
    return Xtr, leer["train_labels"].astype(int), Xte, leer["test_labels"].astype(int)
