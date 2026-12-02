"""v0.2: capas con campo receptivo y conexiones dispersas."""
import contextlib
import io
import unittest

import numpy as np

from dendrita import Tensor, cross_entropy, no_grad
from dendrita.receptive import (ReceptiveDendriticLayer, SparseLinear, gather_dot, local_fields,
                                random_fields, sparse_fields, union_fields)
from test_autograd import numeric_grads


class ReceptiveTest(unittest.TestCase):
    def test_local_fields_are_square_patches(self):
        idx = local_fields(5, 3, image=(10, 10), field=3, spread=2, margin=2,
                           rng=np.random.default_rng(0))
        self.assertEqual(idx.shape, (5, 3, 9))
        for j in range(5):
            for b in range(3):
                ys, xs = np.divmod(idx[j, b], 10)
                self.assertEqual((ys.max() - ys.min(), xs.max() - xs.min()), (2, 2))
                self.assertEqual(len(set(idx[j, b])), 9)

    def test_random_fields_have_distinct_inputs(self):
        idx = random_fields(4, 2, inputs=50, fan_in=7, rng=np.random.default_rng(0))
        self.assertTrue(all(len(set(r)) == 7 for r in idx.reshape(-1, 7)))

    def test_gather_dot_matches_dense(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(5, 12))
        idx = random_fields(3, 2, inputs=12, fan_in=4, rng=rng)
        W = rng.normal(size=idx.shape)
        denso = np.zeros((3, 2, 12))
        for k in range(3):
            for b in range(2):
                denso[k, b, idx[k, b]] = W[k, b]
        esperado = np.einsum("nd,kbd->nkb", X, denso)
        np.testing.assert_allclose(gather_dot(Tensor(X), idx, Tensor(W)).data, esperado)

    def test_gradients_match_numeric(self):
        rng = np.random.default_rng(3)
        layer = ReceptiveDendriticLayer(random_fields(4, 3, inputs=10, fan_in=4, rng=rng), inputs=10,
                                        branch_act="tanh", soma_act="tanh", rng=rng)
        layer.prune(2, 1)
        X = rng.normal(size=(5, 10))
        t = rng.integers(0, 4, 5)

        def loss():
            return cross_entropy(layer(Tensor(X)) * 2.0, t)

        loss().backward()
        params = [layer.W, layer.c, layer.g, layer.b]
        numeric = numeric_grads(lambda: loss().item(), [p.data for p in params])
        for p, n in zip(params, numeric):
            np.testing.assert_allclose(p.grad, n, rtol=1e-5, atol=1e-7)
        self.assertEqual(layer.num_params(), 11 * (4 + 2) + 4)

    def test_growth_with_field_preserves_function(self):
        rng = np.random.default_rng(1)
        layer = ReceptiveDendriticLayer(random_fields(3, 2, inputs=8, fan_in=3, rng=rng), inputs=8, rng=rng)
        X = rng.normal(size=(6, 8))
        with no_grad():
            antes = layer(Tensor(X)).data.copy()
        slot = layer.grow(1, rng.normal(size=3), 0.1, field=np.array([0, 5, 7]))
        with no_grad():
            np.testing.assert_allclose(layer(Tensor(X)).data, antes)
        np.testing.assert_array_equal(layer.fields[1, slot], [0, 5, 7])

    def test_sparse_linear(self):
        rng = np.random.default_rng(2)
        capa = SparseLinear(sparse_fields(4, inputs=6, fan_in=2, rng=rng), rng)
        X = rng.normal(size=(3, 6))
        (capa(Tensor(X)) ** 2).sum().backward()
        self.assertEqual(capa.W.grad.shape, (4, 2))
        self.assertEqual(capa.num_params(), 4 * 2 + 4)


class UnionFieldsTest(unittest.TestCase):
    def test_union_matches_dendritic_inputs_and_counts_params(self):
        fields = np.array([[[0, 1, 2], [2, 3, 4]], [[5, 6, 7], [7, 8, 9]]])
        live = np.array([[1, 1], [1, 0]])
        campos, validos = union_fields(fields, live)
        self.assertEqual(set(campos[0][validos[0] == 1]), {0, 1, 2, 3, 4})
        self.assertEqual(set(campos[1][validos[1] == 1]), {5, 6, 7})
        capa = SparseLinear(campos, np.random.default_rng(0), valid=validos)
        self.assertEqual(capa.num_params(), 5 + 3 + 2)
        X = np.random.default_rng(1).normal(size=(4, 10))
        (capa(Tensor(X)) ** 2).sum().backward()
        self.assertTrue(np.all(capa.W.grad[validos == 0] == 0))


class MnistReaderTest(unittest.TestCase):
    def test_reads_idx_files(self):
        import gzip
        import tempfile
        from pathlib import Path

        from dendrita.mnist import FILES, load_mnist

        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            for clave, (nombre, _) in FILES.items():
                n = 5 if "train" in clave else 3
                if "images" in clave:
                    cabecera = (2051).to_bytes(4, "big") + n.to_bytes(4, "big") + (28).to_bytes(4, "big") * 2
                    datos = rng.integers(0, 256, n * 784, dtype=np.uint8).tobytes()
                else:
                    cabecera = (2049).to_bytes(4, "big") + n.to_bytes(4, "big")
                    datos = np.arange(n, dtype=np.uint8).tobytes()
                with gzip.open(Path(tmp) / nombre, "wb") as f:
                    f.write(cabecera + datos)
            Xtr, ytr, Xte, yte = load_mnist(tmp)
            Xr, _, _, _ = load_mnist(tmp, raw=True)
        self.assertEqual((Xtr.shape, Xte.shape), ((5, 784), (3, 784)))
        np.testing.assert_array_equal(ytr, np.arange(5))
        self.assertTrue(0.0 <= Xtr.min() and Xtr.max() <= 1.0)
        self.assertEqual(Xr.dtype, np.uint8)

    def test_emnist_letters_are_untransposed_and_zero_based(self):
        import gzip
        import io
        import tempfile
        import zipfile
        from pathlib import Path

        from dendrita.emnist import load_emnist

        normal = np.zeros((28, 28), np.uint8)
        normal[2, 5:20] = 255                  # una barra horizontal arriba
        guardada = normal.T.copy()             # EMNIST guarda las imágenes traspuestas

        def idx(cabecera_magica, forma, datos):
            cab = cabecera_magica.to_bytes(4, "big") + b"".join(n.to_bytes(4, "big") for n in forma)
            buf = io.BytesIO()
            with gzip.GzipFile(fileobj=buf, mode="wb") as g:
                g.write(cab + datos)
            return buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(Path(tmp) / "gzip.zip", "w") as z:
                for parte, n in (("train", 3), ("test", 2)):
                    z.writestr(f"gzip/emnist-letters-{parte}-images-idx3-ubyte.gz",
                               idx(2051, (n, 28, 28), np.stack([guardada] * n).tobytes()))
                    z.writestr(f"gzip/emnist-letters-{parte}-labels-idx1-ubyte.gz",
                               idx(2049, (n,), np.array([1, 26, 2][:n], np.uint8).tobytes()))
            Xtr, ytr, Xte, yte, etiquetas = load_emnist(directory=tmp, raw=True)
        np.testing.assert_array_equal(Xtr[0].reshape(28, 28), normal)
        np.testing.assert_array_equal(ytr, [0, 25, 1])
        self.assertEqual((etiquetas[0], etiquetas[25]), ("A", "Z"))

    def test_corrupt_download_is_rejected_and_deleted(self):
        import io
        import tempfile
        from pathlib import Path
        from unittest import mock

        from dendrita.mnist import load_mnist

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("urllib.request.urlopen", return_value=io.BytesIO(b"no es MNIST")), \
                contextlib.redirect_stdout(io.StringIO()):   # sin el aviso «descargando…»: no descarga nada
            with self.assertRaises(OSError):
                load_mnist(tmp, download_if_missing=True)
            self.assertEqual(list(Path(tmp).iterdir()), [])   # ni el archivo ni el .part

    def test_network_failure_is_an_oserror_and_leaves_nothing(self):
        import tempfile
        import urllib.error
        from pathlib import Path
        from unittest import mock

        from dendrita.mnist import load_mnist

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("sin conexión")), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(OSError):
                load_mnist(tmp, download_if_missing=True)
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
