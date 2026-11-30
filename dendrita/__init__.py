"""Dendrita: redes neuronales con neuronas dendríticas que crecen y se podan solas.

Escrita desde cero sobre NumPy (motor autograd propio, sin frameworks).
"""
from .growth import Event, Gardener
from .nn import (Activation, DendriticLayer, Linear, Module, Parameter, Sequential,
                 dendritic_net, mlp)
from .optim import SGD, Adam
from .tensor import Tensor, cross_entropy, no_grad
from .train import accuracy, fit

__version__ = "0.1.0"

__all__ = [
    "Tensor", "cross_entropy", "no_grad",
    "Module", "Parameter", "Linear", "Activation", "Sequential", "DendriticLayer",
    "mlp", "dendritic_net",
    "SGD", "Adam",
    "Gardener", "Event",
    "fit", "accuracy",
]
