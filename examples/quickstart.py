"""Ejemplo mínimo: una red dendrítica que crece sola aprende las espirales.

Uso:  python examples/quickstart.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dendrita import Adam, Gardener, accuracy, dendritic_net, fit  # noqa: E402
from dendrita.data import spirals, train_test_split  # noqa: E402

X, y = spirals(1500, turns=3.0, noise=0.08, seed=0)
Xtr, ytr, Xte, yte = train_test_split(X, y, seed=0)

# 2 entradas → 8 neuronas dendríticas → 8 neuronas dendríticas → 2 clases.
# Cada neurona empieza con una sola rama.
net = dendritic_net([2, 8, 8, 2], seed=0)
opt = Adam(net.parameters(), lr=0.01)
jardinero = Gardener(net, opt, patience=40, sprouts=2, seed=0)

print(f"Parámetros al empezar: {net.num_params()}")
fit(net, Xtr, ytr, epochs=3000, gardener=jardinero, verbose=500)

print(f"\nAcierto en test: {accuracy(net, Xte, yte):.1%}")
print(f"Parámetros al terminar: {net.num_params()}")
print(net)
for e in jardinero.history:
    accion = "brota" if e.kind == "sprout" else "se poda"
    print(f"  época {e.epoch:4d}: {accion} una rama en la capa {e.layer}, neurona {e.neuron}")
