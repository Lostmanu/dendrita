"""Cargador de EMNIST: letras escritas a mano, en el mismo formato IDX que MNIST.

EMNIST (Cohen et al., 2017) se obtuvo de la NIST Special Database 19. El
conjunto «letters» tiene 145.600 letras en 26 clases: cada clase junta la
mayúscula y la minúscula (A y a son la misma clase).

El archivo oficial del NIST pesa unos 562 MB y no viene con el repositorio. Si
falta, ``load_emnist(download_if_missing=True)`` lo descarga en data/emnist/ y
comprueba su huella SHA-256; después se extraen solo los archivos que se usan.

Ojo: las imágenes de EMNIST están guardadas traspuestas respecto a MNIST
(filas por columnas); este cargador las devuelve ya en la orientación normal.
"""
from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .mnist import _read_idx, to_unit  # noqa: F401  (to_unit se reexporta por comodidad)

URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
TAMANO = 561_753_746
# El NIST no publica una huella; esta es la del archivo oficial descargado el 30-11-2026
# (last-modified del servidor: 14-03-2024). Si el NIST lo cambia, la descarga avisará.
SHA256 = "fb9bb67e33772a9cc0b895e4ecf36d2cf35be8b709693c3564cea2a019fcda8e"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "emnist"
LETRAS = [chr(ord("A") + i) for i in range(26)]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def download(directory: Path = DEFAULT_DIR, timeout: float = 60.0) -> Path:
    """Descarga gzip.zip (unos 562 MB) si falta. Escribe en «.part» y comprueba tamaño y huella."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    destino = directory / "gzip.zip"
    if destino.exists() and destino.stat().st_size == TAMANO:
        return destino
    print("descargando EMNIST (unos 562 MB)…")
    parcial = destino.with_name("gzip.zip.part")
    try:
        with urllib.request.urlopen(URL, timeout=timeout) as respuesta, open(parcial, "wb") as f:
            shutil.copyfileobj(respuesta, f, length=1 << 20)
        if parcial.stat().st_size != TAMANO:
            raise OSError(f"EMNIST incompleto: {parcial.stat().st_size} bytes en lugar de {TAMANO}")
        if SHA256 is not None and _sha256(parcial) != SHA256:
            raise OSError("la huella SHA-256 de EMNIST no coincide: descarga dañada")
        parcial.replace(destino)
    finally:
        if parcial.exists():
            parcial.unlink()
    return destino


def _files(split: str) -> dict[str, str]:
    return {
        "train_images": f"emnist-{split}-train-images-idx3-ubyte.gz",
        "train_labels": f"emnist-{split}-train-labels-idx1-ubyte.gz",
        "test_images": f"emnist-{split}-test-images-idx3-ubyte.gz",
        "test_labels": f"emnist-{split}-test-labels-idx1-ubyte.gz",
    }


def extract(split: str = "letters", directory: Path = DEFAULT_DIR) -> None:
    """Saca de gzip.zip los cuatro archivos del conjunto pedido (si no están ya)."""
    directory = Path(directory)
    nombres = _files(split).values()
    if all((directory / n).exists() for n in nombres):
        return
    with zipfile.ZipFile(directory / "gzip.zip") as z:
        miembros = {Path(m).name: m for m in z.namelist()}
        for n in nombres:
            if n not in miembros:
                raise OSError(f"{n} no está en gzip.zip")
            with z.open(miembros[n]) as origen, open(directory / n, "wb") as f:
                shutil.copyfileobj(origen, f)


def load_emnist(split: str = "letters", directory: Path | str = DEFAULT_DIR,
                download_if_missing: bool = False, raw: bool = False):
    """Devuelve ``(X_train, y_train, X_test, y_test, etiquetas)``.

    Las imágenes salen aplanadas (784 valores, fila a fila, ya en orientación
    normal). En «letters» las etiquetas van de 0 (A/a) a 25 (Z/z).
    """
    if split != "letters":
        raise ValueError("por ahora solo se admite el conjunto 'letters'")
    directory = Path(directory)
    nombres = _files(split)
    if not all((directory / n).exists() for n in nombres.values()):
        if not (directory / "gzip.zip").exists():
            if not download_if_missing:
                raise FileNotFoundError(
                    f"Falta EMNIST en {directory}. Usa load_emnist(download_if_missing=True) "
                    f"o descarga {URL} en esa carpeta.")
            download(directory)
        extract(split, directory)
    leer = {k: _read_idx(directory / n) for k, n in nombres.items()}

    def imagenes(a: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(a.reshape(-1, 28, 28).transpose(0, 2, 1)).reshape(-1, 784)

    Xtr, Xte = imagenes(leer["train_images"]), imagenes(leer["test_images"])
    ytr = leer["train_labels"].astype(int) - 1
    yte = leer["test_labels"].astype(int) - 1
    if not raw:
        Xtr, Xte = to_unit(Xtr), to_unit(Xte)
    return Xtr, ytr, Xte, yte, list(LETRAS)
