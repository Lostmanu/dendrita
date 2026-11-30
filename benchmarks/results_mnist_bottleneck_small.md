### Cuello de botella · presupuesto pequeño · 3 semillas · 10 épocas

| Modelo | Unidades antes de la salida | Parámetros | Acierto en test |
|---|---|---|---|
| Dendrítica | 32 | 4970 | 94.99 ± 0.22 % |
| Dendrítica | 64 | 4962 | 95.30 ± 0.28 % |
| MLP disperso, mismos píxeles por unidad | 32 | 3167 | 94.45 ± 0.13 % |
| MLP disperso, mismos píxeles por unidad | 64 | 3969 | 95.95 ± 0.27 % |
| MLP disperso, mismo presupuesto por unidad | 32 | 4970 | 95.52 ± 0.10 % |
| MLP disperso, mismo presupuesto por unidad | 64 | 4962 | 96.38 ± 0.07 % |
| Referencia: MLP disperso, una unidad por parche | 184 | 4978 | 96.00 ± 0.13 % |

Mejora al pasar de 32 a 64 unidades antes de la salida, por semilla (puntos porcentuales de acierto en test):

| Semilla | Dendrítica | MLP, mismos píxeles | MLP, mismo presupuesto | ¿Mejora más la dendrítica que ambos MLP? | Referencia |
|---|---|---|---|---|---|
| 0 | 95.12 → 95.69 % (+0.57) | +1.42 | +0.93 | no | 95.90 % |
| 1 | 95.17 → 95.15 % (-0.02) | +1.76 | +0.91 | no | 96.18 % |
| 2 | 94.67 → 95.06 % (+0.39) | +1.32 | +0.72 | no | 95.91 % |

La dendrítica mejora más que el MLP con los mismos píxeles en 0 de 3 semillas y más que el MLP con el mismo presupuesto en 0 de 3. **No se cumple el criterio**: el cuello de botella no explica la desventaja de forma consistente.
