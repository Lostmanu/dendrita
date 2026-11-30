### MNIST · 3 semillas · 10 épocas · acierto en test (media ± desviación)

| Tamaño | Modelo | Parámetros | Acierto en test | Acierto en entrenamiento |
|---|---|---|---|---|
| pequeño | Dendrítica, parches 4×4 | 4.970 | 94.99 ± 0.22 % | 95.11 % |
| pequeño | Dendrítica, píxeles al azar | 4.970 | 93.89 ± 0.38 % | 94.37 % |
| pequeño | MLP denso | 4.780 | 90.78 ± 0.19 % | 91.23 % |
| pequeño | MLP disperso, píxeles al azar | 4.978 | 94.73 ± 0.23 % | 95.03 % |
| pequeño | MLP disperso, parches 4×4 | 4.978 | 96.00 ± 0.13 % | 96.31 % |
| mediano | Dendrítica, parches 4×4 | 19.146 | 97.53 ± 0.06 % | 98.13 % |
| mediano | Dendrítica, píxeles al azar | 19.146 | 96.46 ± 0.09 % | 97.51 % |
| mediano | MLP denso | 19.090 | 95.94 ± 0.11 % | 97.02 % |
| mediano | MLP disperso, píxeles al azar | 19.153 | 97.06 ± 0.14 % | 98.17 % |
| mediano | MLP disperso, parches 4×4 | 19.153 | 97.69 ± 0.03 % | 98.62 % |

<details><summary>Resultados por semilla</summary>

| Tamaño | Modelo | Semilla | Acierto en test | Tiempo |
|---|---|---|---|---|
| pequeño | Dendrítica, parches 4×4 | 0 | 95.12 % | 41 s |
| pequeño | Dendrítica, parches 4×4 | 1 | 95.17 % | 32 s |
| pequeño | Dendrítica, parches 4×4 | 2 | 94.67 % | 23 s |
| pequeño | Dendrítica, píxeles al azar | 0 | 94.42 % | 24 s |
| pequeño | Dendrítica, píxeles al azar | 1 | 93.57 % | 23 s |
| pequeño | Dendrítica, píxeles al azar | 2 | 93.69 % | 23 s |
| pequeño | MLP denso | 0 | 90.60 % | 4 s |
| pequeño | MLP denso | 1 | 91.05 % | 4 s |
| pequeño | MLP denso | 2 | 90.69 % | 4 s |
| pequeño | MLP disperso, píxeles al azar | 0 | 94.94 % | 16 s |
| pequeño | MLP disperso, píxeles al azar | 1 | 94.84 % | 16 s |
| pequeño | MLP disperso, píxeles al azar | 2 | 94.42 % | 15 s |
| pequeño | MLP disperso, parches 4×4 | 0 | 95.90 % | 26 s |
| pequeño | MLP disperso, parches 4×4 | 1 | 96.18 % | 25 s |
| pequeño | MLP disperso, parches 4×4 | 2 | 95.91 % | 26 s |
| mediano | Dendrítica, parches 4×4 | 0 | 97.60 % | 1306 s |
| mediano | Dendrítica, parches 4×4 | 1 | 97.45 % | 1308 s |
| mediano | Dendrítica, parches 4×4 | 2 | 97.55 % | 1289 s |
| mediano | Dendrítica, píxeles al azar | 0 | 96.34 % | 1404 s |
| mediano | Dendrítica, píxeles al azar | 1 | 96.48 % | 482 s |
| mediano | Dendrítica, píxeles al azar | 2 | 96.56 % | 481 s |
| mediano | MLP denso | 0 | 95.90 % | 6 s |
| mediano | MLP denso | 1 | 96.09 % | 5 s |
| mediano | MLP denso | 2 | 95.83 % | 5 s |
| mediano | MLP disperso, píxeles al azar | 0 | 97.23 % | 404 s |
| mediano | MLP disperso, píxeles al azar | 1 | 96.88 % | 313 s |
| mediano | MLP disperso, píxeles al azar | 2 | 97.08 % | 88 s |
| mediano | MLP disperso, parches 4×4 | 0 | 97.69 % | 80 s |
| mediano | MLP disperso, parches 4×4 | 1 | 97.65 % | 80 s |
| mediano | MLP disperso, parches 4×4 | 2 | 97.73 % | 80 s |

</details>
