"""Motor de diferenciación automática (autograd) en modo inverso, escrito sobre NumPy.

Cada operación entre ``Tensor`` guarda a sus "padres" y una función que sabe
propagar el gradiente hacia ellos. ``backward()`` recorre el grafo en orden
topológico inverso y aplica la regla de la cadena.

No depende de PyTorch, TensorFlow ni JAX: solo NumPy.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np

DTYPE = np.float64
_GRAD_ENABLED = True


@contextmanager
def no_grad():
    """Desactiva la construcción del grafo (más rápido para evaluar)."""
    global _GRAD_ENABLED
    previo = _GRAD_ENABLED
    _GRAD_ENABLED = False
    try:
        yield
    finally:
        _GRAD_ENABLED = previo


def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """Suma el gradiente sobre los ejes que NumPy expandió por *broadcasting*."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    __array_priority__ = 1000  # que NumPy delegue en Tensor al operar con arrays

    def __init__(self, data, requires_grad: bool = False, _parents: tuple = (), _op: str = ""):
        self.data = np.asarray(data, dtype=DTYPE)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._parents = _parents
        self._backward = None
        self._op = _op

    # ------------------------------------------------------------------ utilidades
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    def item(self) -> float:
        return float(self.data)

    def numpy(self) -> np.ndarray:
        return self.data

    def __repr__(self):
        return f"Tensor({self.data!r}, requires_grad={self.requires_grad})"

    @staticmethod
    def _wrap(x) -> "Tensor":
        return x if isinstance(x, Tensor) else Tensor(x)

    def _accum(self, g: np.ndarray) -> None:
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = np.array(g, dtype=DTYPE, copy=True)
        else:
            self.grad = self.grad + g

    def _make(self, data, parents: tuple, op: str, backward) -> "Tensor":
        req = _GRAD_ENABLED and any(p.requires_grad for p in parents)
        out = Tensor(data, requires_grad=req, _parents=parents if req else (), _op=op)
        if req:
            out._backward = backward
        return out

    # ------------------------------------------------------------------ backward
    def backward(self, grad: np.ndarray | None = None) -> None:
        if grad is None:
            if self.data.size != 1:
                raise ValueError("backward() sin gradiente solo vale para escalares")
            grad = np.ones_like(self.data)

        # Orden topológico iterativo (sin recursión, sirve para grafos profundos).
        topo, visitados = [], set()
        pila = [(self, False)]
        while pila:
            nodo, procesado = pila.pop()
            if procesado:
                topo.append(nodo)
                continue
            if id(nodo) in visitados:
                continue
            visitados.add(id(nodo))
            pila.append((nodo, True))
            for p in nodo._parents:
                if id(p) not in visitados:
                    pila.append((p, False))

        self._accum(grad)
        for nodo in reversed(topo):
            if nodo._backward is not None and nodo.grad is not None:
                nodo._backward(nodo.grad)

    # ------------------------------------------------------------------ aritmética
    def __add__(self, other):
        other = Tensor._wrap(other)

        def bw(g):
            if self.requires_grad:
                self._accum(_unbroadcast(g, self.shape))
            if other.requires_grad:
                other._accum(_unbroadcast(g, other.shape))

        return self._make(self.data + other.data, (self, other), "+", bw)

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        return self._make(-self.data, (self,), "neg", lambda g: self._accum(-g))

    def __sub__(self, other):
        return self + (-Tensor._wrap(other))

    def __rsub__(self, other):
        return Tensor._wrap(other) + (-self)

    def __mul__(self, other):
        other = Tensor._wrap(other)

        def bw(g):
            if self.requires_grad:
                self._accum(_unbroadcast(g * other.data, self.shape))
            if other.requires_grad:
                other._accum(_unbroadcast(g * self.data, other.shape))

        return self._make(self.data * other.data, (self, other), "*", bw)

    def __rmul__(self, other):
        return self * other

    def __pow__(self, p):
        if isinstance(p, Tensor):
            raise TypeError("solo se admiten exponentes escalares")

        def bw(g):
            self._accum(g * p * self.data ** (p - 1))

        return self._make(self.data ** p, (self,), f"**{p}", bw)

    def __truediv__(self, other):
        return self * Tensor._wrap(other) ** -1

    def __rtruediv__(self, other):
        return Tensor._wrap(other) * self ** -1

    def __matmul__(self, other):
        other = Tensor._wrap(other)
        if self.ndim < 2 or other.ndim < 2:
            raise ValueError("matmul requiere tensores de al menos 2 dimensiones")

        def bw(g):
            if self.requires_grad:
                self._accum(_unbroadcast(g @ np.swapaxes(other.data, -1, -2), self.shape))
            if other.requires_grad:
                other._accum(_unbroadcast(np.swapaxes(self.data, -1, -2) @ g, other.shape))

        return self._make(self.data @ other.data, (self, other), "@", bw)

    # ------------------------------------------------------------------ reducciones
    def sum(self, axis=None, keepdims: bool = False):
        def bw(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._accum(np.broadcast_to(g, self.shape))

        return self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum", bw)

    def mean(self, axis=None, keepdims: bool = False):
        out = self.sum(axis=axis, keepdims=keepdims)
        n = self.data.size / max(out.data.size, 1)
        return out * (1.0 / n)

    def prod(self, axis: int = -1):
        """Producto a lo largo de ``axis``. El gradiente usa productos prefijo y
        sufijo, así que es exacto aunque algún factor valga cero."""
        x = self.data

        def bw(g):
            xm = np.moveaxis(x, axis, -1)
            unos = np.ones(xm.shape[:-1] + (1,))
            prefijo = np.cumprod(np.concatenate([unos, xm[..., :-1]], axis=-1), axis=-1)
            inv = np.flip(xm, axis=-1)
            sufijo = np.flip(np.cumprod(np.concatenate([unos, inv[..., :-1]], axis=-1), axis=-1), axis=-1)
            resto = np.moveaxis(prefijo * sufijo, -1, axis)
            self._accum(np.expand_dims(g, axis) * resto)

        return self._make(np.prod(x, axis=axis), (self,), "prod", bw)

    def logsumexp(self, axis: int = -1, keepdims: bool = True):
        m = self.data.max(axis=axis, keepdims=True)
        e = np.exp(self.data - m)
        s = e.sum(axis=axis, keepdims=True)
        out = m + np.log(s)
        soft = e / s
        if not keepdims:
            out = np.squeeze(out, axis=axis)

        def bw(g):
            if not keepdims:
                g = np.expand_dims(g, axis)
            self._accum(g * soft)

        return self._make(out, (self,), "logsumexp", bw)

    # ------------------------------------------------------------------ funciones elementales
    def exp(self):
        out = np.exp(self.data)
        return self._make(out, (self,), "exp", lambda g: self._accum(g * out))

    def log(self):
        return self._make(np.log(self.data), (self,), "log", lambda g: self._accum(g / self.data))

    def tanh(self):
        out = np.tanh(self.data)
        return self._make(out, (self,), "tanh", lambda g: self._accum(g * (1.0 - out * out)))

    def relu(self):
        mascara = self.data > 0
        return self._make(self.data * mascara, (self,), "relu", lambda g: self._accum(g * mascara))

    def sigmoid(self):
        out = 0.5 * (1.0 + np.tanh(0.5 * self.data))  # forma numéricamente estable
        return self._make(out, (self,), "sigmoid", lambda g: self._accum(g * out * (1.0 - out)))

    # ------------------------------------------------------------------ forma
    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        original = self.shape
        return self._make(self.data.reshape(shape), (self,), "reshape",
                          lambda g: self._accum(g.reshape(original)))

    def transpose(self, *axes):
        if not axes:
            axes = tuple(reversed(range(self.ndim)))
        inversa = tuple(np.argsort(axes))
        return self._make(self.data.transpose(axes), (self,), "transpose",
                          lambda g: self._accum(g.transpose(inversa)))

    @property
    def T(self):
        return self.transpose()


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Entropía cruzada media. ``targets`` son índices de clase enteros."""
    n, c = logits.shape
    onehot = np.zeros((n, c), dtype=DTYPE)
    onehot[np.arange(n), targets] = 1.0
    log_probs = logits - logits.logsumexp(axis=1, keepdims=True)
    return -(log_probs * onehot).sum() * (1.0 / n)
