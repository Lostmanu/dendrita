# Dendrita 🌿

**Dendrita es un laboratorio para ver por dentro cómo aprende una red neuronal y poner a prueba una idea propia con rigor.**

**Estado:** proyecto terminado (v0.2.0), sin desarrollo activo. Abajo están todos los resultados, también los
negativos; el último control de la v0.2 se decidió con un criterio fijado antes de ejecutarlo.

**Pruébalo sin instalar nada:** [la demo del entrenamiento](https://lostmanu.github.io/dendrita/) y
[«Dibuja un número o una letra»](https://lostmanu.github.io/dendrita/dibuja/), en el navegador.

## En resumen

### Lo más distintivo

- **Un motor de redes neuronales escrito desde cero**, en Python y NumPy, sin PyTorch ni TensorFlow. El cálculo de
  gradientes, las capas, los optimizadores y el bucle de entrenamiento se pueden leer línea a línea, y cada operación
  está comprobada contra derivadas calculadas numéricamente.
- **El entrenamiento, visible.** Una demo muestra cómo la red aprende a separar dos espirales, cómo les brotan ramas a
  sus neuronas y cómo baja su pérdida, al lado de una red clásica.
- **Un benchmark que pone a prueba la idea original**: varias semillas, los mismos datos para todos los modelos y
  controles pensados para descartar explicaciones alternativas, también cuando el resultado no favorece a Dendrita.

### La idea en breve

Las neuronas de Dendrita tienen ramas: cada rama procesa la entrada por separado y el soma combina lo que ven, una
idea inspirada en las neuronas piramidales (Poirazi, Brannon y Mel, 2003). Durante el entrenamiento, un «jardinero»
añade ramas cuando la pérdida deja de bajar y poda las que apenas aportan. Cada rama nueva entra con peso cero, así que
al incorporarla la salida de la red se conserva en ese instante. Por ahora el jardinero solo funciona con ramas que ven
toda la entrada, así que se usó en los experimentos 2D; las redes de MNIST y las de la página de escritura tienen un
número fijo de ramas. Preservar la función al ampliar una red tiene precedentes, como
[Net2Net](https://arxiv.org/abs/1511.05641) (Chen, Goodfellow y Shlens, 2016); lo particular de Dendrita es aplicarlo
a las ramas de cada neurona.

### Qué cambia respecto al MLP de los experimentos

| | MLP de referencia | Dendrita |
|---|---|---|
| Neurona | Suma ponderada de sus entradas y una activación | Varias ramas, cada una con su activación, que el soma combina |
| Forma de la red | Fija | Ramas que brotan y se podan durante el entrenamiento (experimentos 2D) |
| Conexiones en MNIST | Densas, o dispersas con parches de 4 × 4 (control) | Cada rama mira un parche de 4 × 4 |
| Lo que no cambia | Mismos datos y particiones, mismas semillas, el mismo número de parámetros o el más parecido posible, el mismo optimizador (Adam), la misma tasa de aprendizaje y las mismas épocas | |

Los modelos probados tienen entre unos 150 y unos 59.000 parámetros y se entrenan en el procesador en segundos o
minutos.

### Resultados en breve

- **Datos 2D.** La red crece sola desde unos 150 parámetros y mejora sobre su versión de partida (en la demo, del
  92–93 % al 99,8 % de acierto en las espirales de 3 vueltas). Pero no está demostrado que crecer ayude: entrenar desde
  cero esa misma forma final da resultados parecidos (crecer gana en 10 de 20 ejecuciones y en los anillos queda 2,2
  puntos por debajo). Y un MLP con el mismo número de parámetros acierta igual o más en las cuatro tareas probadas, con
  cinco semillas por tarea.
- **MNIST.** Los parches locales mejoraron el acierto de ambas arquitecturas. En el control de unos 5.000 parámetros,
  el MLP disperso con el mismo presupuesto superó a la dendrítica evaluada tanto con 32 como con 64 unidades antes de
  la salida; su ventaja aumentó de 0,53 a 1,08 puntos porcentuales.

### La demo de escritura

En la página «Dibuja un número o una letra», el reconocimiento se ejecuta en el navegador. La red de dígitos acierta
un 97,3 % en el conjunto de prueba de MNIST (10.000 dígitos) y la de letras, un 89,4 % en el de EMNIST Letters (20.800
letras en 26 clases que juntan mayúscula y minúscula, sin Ñ). Con dibujos hechos con el ratón o el dedo puede fallar
más.

### Detrás

32 pruebas automáticas que se ejecutan en GitHub en cada cambio, incluida una que comprueba que el navegador calcula
lo mismo que Python; resultados semilla a semilla en este README; y un comando para reproducir cada experimento y cada
red publicada.

### La pregunta abierta

¿Puede el jardinero aprender qué parches conviene usar y superar a los parches fijos con el mismo presupuesto? Hasta
ahora, la mayor ganancia vino de que cada unidad mire solo 16 píxeles (con unos 5.000 parámetros, el MLP pasa del
90,8 % al 94,7 % con píxeles al azar), y los parches locales añadieron algo más (96,0 %). Aprender dónde mirar queda
como pregunta abierta.

Debajo están la explicación completa, todos los resultados semilla a semilla, las demos y cómo usar la librería.

---

## La idea

Las neuronas artificiales clásicas son muy simples: suman sus entradas y aplican una función. Las neuronas reales
no funcionan así. Sus **dendritas** forman ramas que procesan las señales por separado y de forma no lineal antes
de que lleguen al cuerpo de la célula (el soma). Poirazi, Brannon y Mel (2003) mostraron que una sola neurona
piramidal se comporta como **una red de dos capas**.

Dendrita lleva esa idea a una red entrenable y le añade algo que las redes normales no tienen: **la forma de la red
no está fijada de antemano**.

```
rama b de la neurona j:        h_jb = tanh(w_jb · x + c_jb)

soma aditivo:                  y_j = tanh( Σ_b g_jb · h_jb + b_j )
soma multiplicativo:           y_j = tanh( s_j · Π_b (1 + g_jb · h_jb) + b_j )
```

1. **Todas las neuronas empiezan con una sola rama.** Al principio es una red pequeña y normal.
2. **El jardinero vigila el entrenamiento.** Cuando la pérdida deja de bajar (una meseta), calcula para cada
   neurona cuánto bajaría el error una rama nueva: con ganancia inicial `g = 0`, la derivada de la pérdida respecto a
   `g` es `∂L/∂g = Σᵢ eᵢ · hᵢ`, donde `e` es la señal de error que llega al soma. Prueba muchas ramas candidatas
   (direcciones al azar y la dirección del propio gradiente) y hace brotar las que más prometen.
3. **Crecer nunca rompe nada.** La rama nace con `g = 0`, así que justo después del brote la red calcula
   exactamente lo mismo que antes. Después el entrenamiento decide cuánto debe pesar.
4. **Poda.** Las ramas que apenas aportan se eliminan y su efecto medio pasa al sesgo (o a la escala) de la
   neurona, así que podar casi no cambia la salida.

En el modo **multiplicativo**, cada rama es un factor `(1 + g·h)`. Una rama nueva con `g = 0` vale 1 y tampoco cambia
nada. Al multiplicar ramas, la neurona puede detectar *coincidencias* («esto Y aquello»), algo que con sumas
necesita varias neuronas. Sobre el papel prometía; en la práctica salió peor (ver resultados).

## Resultados

`python benchmarks/compare.py --seeds 5` compara, con los mismos datos de entrenamiento y test en cada semilla:

- **Dendrita (crece)**: 2 capas de 8 neuronas dendríticas que empiezan con 1 rama cada una; el jardinero decide.
- **MLP, mismos parámetros**: un perceptrón clásico de dos capas ocultas con el ancho que iguala los parámetros
  finales de la Dendrita. Ojo: esto **favorece al MLP**, porque le regalamos el tamaño justo que la Dendrita tuvo que
  descubrir.
- **Misma estructura, sin crecer**: la forma final de la Dendrita (mismas ramas por neurona) entrenada desde cero.
  Sirve para saber si lo que ayuda es crecer o la arquitectura.

Nadie tiene ajuste de hiperparámetros a medida: todos usan Adam con tasa 0,01 y 3000 épocas.

### Soma aditivo · 5 semillas · 3000 épocas · acierto en test (media ± desviación)

| Tarea | Dendrita (crece) | MLP, mismos parámetros | Misma estructura, sin crecer | Parámetros (Dendrita / MLP) | Dendrita > MLP | Crecer > sin crecer |
|---|---|---|---|---|---|---|
| Espirales (3 vueltas) | 98.9 ± 1.1 % | 99.7 ± 0.3 % | 98.3 ± 1.5 % | 187 / 189 | 1 de 5 | 3 de 5 |
| Espirales (3 clases) | 99.4 ± 0.4 % | 99.8 ± 0.1 % | 97.6 ± 3.5 % | 169 / 173 | 0 de 5 | 3 de 5 |
| Tablero 6×6 | 85.0 ± 3.5 % | 90.4 ± 2.1 % | 84.5 ± 3.2 % | 201 / 201 | 0 de 5 | 4 de 5 |
| Anillos (5) | 94.5 ± 1.9 % | 97.2 ± 1.1 % | 96.8 ± 0.6 % | 183 / 184 | 1 de 5 | 0 de 5 |

<details><summary>Resultados por semilla</summary>

| Tarea | Semilla | Dendrita (crece) | MLP, mismos parámetros | Sin crecer | Parámetros (Dendrita / MLP) | Brotes / podas | Ramas por neurona al final |
|---|---|---|---|---|---|---|---|
| Espirales (3 vueltas) | 0 | 99.8 % | 100.0 % (ancho 11) | 95.8 % | 184 / 189 | 8 / 0 | 1-1-1-3-1-5-2-1 · 1-1-1-2-1-1-1-1 |
| Espirales (3 vueltas) | 1 | 99.6 % | 99.1 % (ancho 11) | 97.3 % | 188 / 189 | 6 / 0 | 1-2-1-1-1-1-3-1 · 3-2-1-1-1-1-1-1 |
| Espirales (3 vueltas) | 2 | 98.4 % | 100.0 % (ancho 12) | 99.6 % | 218 / 218 | 18 / 3 | 6-2-1-2-2-2-1-5 · 1-1-1-1-1-2-1-2 |
| Espirales (3 vueltas) | 3 | 99.8 % | 99.8 % (ancho 10) | 98.9 % | 162 / 162 | 4 / 0 | 1-2-3-2-1-1-1-1 · 1-1-1-1-1-1-1-1 |
| Espirales (3 vueltas) | 4 | 96.9 % | 99.6 % (ancho 11) | 99.8 % | 184 / 189 | 8 / 0 | 1-1-5-1-1-1-1-4 · 1-1-2-1-1-1-1-1 |
| Espirales (3 clases) | 0 | 99.3 % | 99.8 % (ancho 10) | 90.7 % | 163 / 173 | 2 / 0 | 2-1-1-1-1-1-2-1 · 1-1-1-1-1-1-1-1 |
| Espirales (3 clases) | 1 | 99.1 % | 99.8 % (ancho 10) | 98.9 % | 163 / 173 | 2 / 0 | 1-1-2-1-1-2-1-1 · 1-1-1-1-1-1-1-1 |
| Espirales (3 clases) | 2 | 100.0 % | 100.0 % (ancho 10) | 98.9 % | 171 / 173 | 4 / 0 | 1-3-1-1-1-1-2-2 · 1-1-1-1-1-1-1-1 |
| Espirales (3 clases) | 3 | 98.9 % | 99.6 % (ancho 10) | 99.8 % | 179 / 173 | 6 / 0 | 4-1-1-1-2-3-1-1 · 1-1-1-1-1-1-1-1 |
| Espirales (3 clases) | 4 | 99.8 % | 99.8 % (ancho 10) | 100.0 % | 171 / 173 | 4 / 0 | 2-2-1-1-1-1-1-3 · 1-1-1-1-1-1-1-1 |
| Tablero 6×6 | 0 | 86.7 % | 89.3 % (ancho 12) | 86.0 % | 212 / 218 | 24 / 12 | 5-4-1-2-1-2-1-1 · 1-1-2-3-1-1-1-1 |
| Tablero 6×6 | 1 | 90.0 % | 91.3 % (ancho 12) | 85.6 % | 210 / 218 | 28 / 15 | 6-1-2-1-6-1-1-1 · 2-2-1-1-1-1-1-1 |
| Tablero 6×6 | 2 | 84.7 % | 91.8 % (ancho 11) | 78.9 % | 198 / 189 | 88 / 78 | 4-1-2-1-5-1-1-1 · 1-1-1-1-1-2-1-2 |
| Tablero 6×6 | 3 | 79.1 % | 86.9 % (ancho 11) | 88.4 % | 190 / 189 | 96 / 88 | 1-4-2-1-1-1-2-2 · 1-2-1-1-1-1-1-2 |
| Tablero 6×6 | 4 | 84.4 % | 92.7 % (ancho 11) | 83.8 % | 194 / 189 | 48 / 36 | 1-1-7-1-1-1-7-1 · 1-1-1-1-1-1-1-1 |
| Anillos (5) | 0 | 94.7 % | 97.6 % (ancho 10) | 97.3 % | 158 / 162 | 4 / 1 | 1-2-2-1-1-1-1-2 · 1-1-1-1-1-1-1-1 |
| Anillos (5) | 1 | 96.4 % | 95.1 % (ancho 10) | 97.1 % | 154 / 162 | 2 / 0 | 1-1-1-1-2-1-1-2 · 1-1-1-1-1-1-1-1 |
| Anillos (5) | 2 | 95.8 % | 97.8 % (ancho 11) | 95.8 % | 194 / 189 | 22 / 13 | 1-1-3-3-2-1-3-1 · 1-1-1-1-1-2-1-2 |
| Anillos (5) | 3 | 94.9 % | 97.6 % (ancho 11) | 97.3 % | 178 / 189 | 12 / 4 | 3-1-1-3-1-1-3-3 · 1-1-1-1-1-1-1-1 |
| Anillos (5) | 4 | 90.9 % | 98.0 % (ancho 12) | 96.2 % | 230 / 218 | 56 / 35 | 4-1-7-4-1-1-3-8 · 1-1-1-1-1-1-1-1 |

</details>

### Soma multiplicativo · 5 semillas · 3000 épocas · acierto en test (media ± desviación)

| Tarea | Dendrita (crece) | MLP, mismos parámetros | Misma estructura, sin crecer | Parámetros (Dendrita / MLP) | Dendrita > MLP | Crecer > sin crecer |
|---|---|---|---|---|---|---|
| Espirales (3 vueltas) | 93.3 ± 6.3 % | 99.8 ± 0.2 % | 94.4 ± 3.1 % | 248 / 258 | 0 de 5 | 2 de 5 |
| Espirales (3 clases) | 99.1 ± 0.7 % | 99.8 ± 0.1 % | 99.0 ± 0.6 % | 266 / 264 | 0 de 5 | 2 de 5 |
| Tablero 6×6 | 83.8 ± 3.4 % | 91.3 ± 3.1 % | 78.4 ± 2.6 % | 321 / 317 | 1 de 5 | 5 de 5 |
| Anillos (5) | 94.5 ± 0.9 % | 97.8 ± 0.3 % | 92.5 ± 3.7 % | 251 / 250 | 0 de 5 | 3 de 5 |

<details><summary>Resultados por semilla</summary>

| Tarea | Semilla | Dendrita (crece) | MLP, mismos parámetros | Sin crecer | Parámetros (Dendrita / MLP) | Brotes / podas | Ramas por neurona al final |
|---|---|---|---|---|---|---|---|
| Espirales (3 vueltas) | 0 | 88.7 % | 100.0 % (ancho 16) | 94.2 % | 346 / 354 | 56 / 13 | 8-8-8-6-4-8-4-3 · 1-1-2-1-1-2-1-1 |
| Espirales (3 vueltas) | 1 | 98.2 % | 99.6 % (ancho 12) | 99.6 % | 212 / 218 | 8 / 0 | 2-1-1-1-3-1-2-2 · 2-3-1-1-1-1-1-1 |
| Espirales (3 vueltas) | 2 | 96.7 % | 100.0 % (ancho 12) | 95.1 % | 210 / 218 | 10 / 1 | 1-1-2-4-1-2-1-3 · 1-1-1-1-1-2-1-2 |
| Espirales (3 vueltas) | 3 | 83.3 % | 99.6 % (ancho 14) | 90.4 % | 270 / 282 | 20 / 2 | 1-6-1-1-3-1-6-1 · 1-2-1-1-1-1-1-6 |
| Espirales (3 vueltas) | 4 | 99.8 % | 99.8 % (ancho 12) | 92.4 % | 204 / 218 | 6 / 0 | 1-1-1-1-1-2-1-3 · 1-1-1-1-1-1-4-1 |
| Espirales (3 clases) | 0 | 99.1 % | 99.8 % (ancho 11) | 99.1 % | 199 / 201 | 8 / 1 | 1-1-1-3-1-2-1-5 · 1-1-1-1-1-1-1-1 |
| Espirales (3 clases) | 1 | 99.8 % | 99.8 % (ancho 14) | 99.1 % | 309 / 297 | 28 / 1 | 2-1-1-6-3-6-5-6 · 1-1-1-1-1-1-1-6 |
| Espirales (3 clases) | 2 | 99.8 % | 100.0 % (ancho 13) | 100.0 % | 251 / 263 | 20 / 0 | 1-6-1-8-3-3-1-5 · 1-1-1-1-1-1-1-1 |
| Espirales (3 clases) | 3 | 97.8 % | 99.8 % (ancho 14) | 98.7 % | 309 / 297 | 36 / 6 | 1-2-4-2-8-8-5-5 · 1-1-1-1-1-1-2-3 |
| Espirales (3 clases) | 4 | 99.1 % | 99.8 % (ancho 13) | 98.2 % | 261 / 263 | 24 / 3 | 2-3-1-8-2-8-3-1 · 1-1-1-1-2-1-1-1 |
| Tablero 6×6 | 0 | 80.9 % | 93.3 % (ancho 15) | 76.4 % | 334 / 317 | 64 / 27 | 2-8-5-8-4-2-4-8 · 1-1-1-2-1-2-2-2 |
| Tablero 6×6 | 1 | 80.9 % | 90.9 % (ancho 15) | 78.0 % | 312 / 317 | 52 / 19 | 6-8-2-5-8-7-1-1 · 3-2-1-1-1-1-1-1 |
| Tablero 6×6 | 2 | 83.1 % | 91.3 % (ancho 15) | 75.1 % | 334 / 317 | 50 / 10 | 8-4-8-8-8-1-7-2 · 1-1-1-2-1-1-2-1 |
| Tablero 6×6 | 3 | 83.8 % | 95.1 % (ancho 16) | 80.7 % | 344 / 354 | 56 / 18 | 4-2-1-4-7-7-8-8 · 1-3-1-1-1-1-1-4 |
| Tablero 6×6 | 4 | 90.2 % | 85.8 % (ancho 14) | 82.0 % | 282 / 282 | 36 / 9 | 4-8-1-1-4-1-8-6 · 1-1-2-1-1-1-2-1 |
| Anillos (5) | 0 | 93.8 % | 97.3 % (ancho 15) | 88.9 % | 322 / 317 | 54 / 17 | 8-6-8-3-8-2-3-5 · 1-1-2-1-1-2-1-1 |
| Anillos (5) | 1 | 95.3 % | 97.8 % (ancho 12) | 97.1 % | 206 / 218 | 8 / 0 | 2-2-1-1-4-1-2-1 · 1-2-1-1-1-2-1-1 |
| Anillos (5) | 2 | 94.7 % | 98.0 % (ancho 13) | 87.8 % | 254 / 249 | 24 / 4 | 6-2-7-2-4-3-1-1 · 1-1-1-2-1-1-2-1 |
| Anillos (5) | 3 | 93.1 % | 98.0 % (ancho 13) | 95.8 % | 242 / 249 | 18 / 1 | 1-6-3-1-2-3-6-1 · 1-2-1-1-1-1-1-2 |
| Anillos (5) | 4 | 95.6 % | 98.0 % (ancho 12) | 92.9 % | 232 / 218 | 22 / 6 | 6-1-2-1-3-1-6-3 · 1-1-1-1-1-1-2-1 |

</details>

### Qué se puede concluir

- **Funciona.** La red crece sola desde unos 150 parámetros hasta 169–201 (según la tarea) y aprende cosas que la
  red de partida no resuelve. En la demo de las espirales de 3 vueltas, la red de partida (146 parámetros, una rama
  por neurona) se estanca en torno al 92–93 % en test antes del primer brote; al terminar, con 184 parámetros, llega
  al 99,8 %. Cada brote preserva exactamente lo que la red calcula; los tests lo comprueban.
- **No es más eficiente que una red clásica.** Con los mismos parámetros, el MLP gana en las 4 tareas: la Dendrita
  solo gana en 2 de 20 ejecuciones.
- **No está demostrado que crecer ayude.** Crecer gana a entrenar la estructura final desde cero en 10 de 20
  ejecuciones. En las espirales y el tablero las diferencias de media son menores que la variación entre semillas,
  pero en los anillos crecer queda 2,2 puntos por debajo (94,5 % frente a 96,8 %), más que esa variación, y no gana
  ninguna de las 5 semillas (pierde 4 y empata 1).
- **Las dendritas multiplicativas no ayudan.** Rinden menos que el soma aditivo, crecen más (250–320 parámetros) y
  el MLP del mismo tamaño gana en 17 de 20 ejecuciones (hay 2 empates y la Dendrita solo gana 1). Lo único llamativo: en el tablero, crecer sí gana a la
  estructura fija las 5 veces (83,8 % frente a 78,4 %).
- **Por qué, probablemente:** cada rama ve *todas* las entradas, así que una capa dendrítica es en el fondo un
  perceptrón reordenado, sin ninguna ventaja estructural. Chavlis y Poirazi (2025) obtienen redes dendríticas mucho
  más eficientes que las clásicas en imágenes precisamente porque cada dendrita ve solo un trozo de la entrada (por
  ejemplo un parche de 4×4 píxeles), y atribuyen la ganancia sobre todo a esa conectividad dispersa y estructurada.
  Con 2 entradas (x, y) no hay nada que estructurar. Esa es la hipótesis de la v0.2.

## v0.2: ramas que solo ven un parche de la imagen (MNIST)

**Hipótesis.** Si cada rama solo recibe un trozo de la imagen, la neurona dendrítica deja de ser un perceptrón
reordenado: tiene una estructura que un perceptrón denso no tiene. Chavlis y Poirazi (2025) encuentran que así las
redes dendríticas son mucho más eficientes por parámetro.

**Montaje** (`python benchmarks/mnist_compare.py`): cinco modelos con casi los mismos parámetros, a dos tamaños
(~5.000 y ~19.000), entrenados igual (Adam 0,002, lotes de 128, 10 épocas, 3 semillas). El test de 10.000 imágenes
solo se usa al final.

- **Dendrítica, parches 4×4**: K neuronas × B ramas (32×8 y 64×16); cada rama ve un parche de 4×4 píxeles cerca
  del centro de su neurona.
- **Dendrítica, píxeles al azar**: igual, pero cada rama ve 16 píxeles al azar.
- **MLP denso**: 784 → H → 10.
- **MLP disperso, píxeles al azar**: cada unidad oculta ve 16 píxeles al azar.
- **MLP disperso, parches 4×4**: cada unidad oculta ve un parche de 4×4, colocado igual que las ramas. Es el control
  clave: tiene la misma estructura local que la dendrítica, pero sin dendritas.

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

### Qué se puede concluir

- **Ver solo un trozo de la entrada ayuda muchísimo.** Con ~5.000 parámetros, pasar de un perceptrón denso
  (90,8 %) a unidades que ven 16 píxeles sube al 94,7 % si son píxeles al azar y al 96,0 % si son parches.
- **Las dendritas no añaden nada encima.** Con el mismo tipo de campo (parches 4×4 o 16 píxeles al azar, aunque
  cada modelo sortea los suyos y en distinto número), el perceptrón disperso gana a la red dendrítica en los dos
  tamaños y con los dos tipos de campo: 12 de 12 comparaciones semilla a semilla.
- **La primera impresión engañaba.** Sin el MLP disperso con parches 4×4, la dendrítica con parches parecía ganar a
  todos (95,0 % frente al 94,7 % del MLP disperso al azar). Pero esa ventaja venía de los parches, no de las
  dendritas.
- **Esto no refuta a Chavlis y Poirazi.** Su arquitectura y su entrenamiento son distintos, y ellos mismos atribuyen
  buena parte de la ganancia a la conectividad dispersa y estructurada. Solo dice que *esta* implementación no
  muestra ventaja dendrítica.

Los tiempos de la tabla por semilla varían mucho porque el equipo estaba ocupado con otros procesos; no son una
medida de velocidad.

### Último control: ¿pierde la dendrítica por el cuello de botella del soma?

Arriba, la red dendrítica resume todas sus ramas en solo 32 somas antes de la capa de salida, mientras que el MLP
disperso entrega 184 activaciones al clasificador. Quizá la dendrítica pierde por eso. Para comprobarlo
(`python benchmarks/mnist_bottleneck.py`), con ~5.000 parámetros, se comparan las dos arquitecturas con el **mismo
número de unidades antes de la salida**, 32 y 64, con las mismas semillas:

- **Dendrítica**: las mismas ramas de parches 4×4, repartidas entre 32 somas (8 ramas cada uno) o 64 (3 o 4).
- **MLP disperso, mismos píxeles**: la unidad j ve exactamente los píxeles de la neurona dendrítica j (la unión de
  sus parches), sin dendritas. Tiene menos parámetros, porque los parches se solapan y no hay sesgo ni ganancia por
  rama.
- **MLP disperso, mismo presupuesto**: como el anterior, pero con parches cercanos extra hasta igualar *exactamente*
  los parámetros de cada neurona dendrítica.

**Criterio, fijado antes de ejecutar:** si al pasar de 32 a 64 unidades la dendrítica mejora más que el MLP en todas
las semillas, el cuello de botella gana peso y se repite con ~19.000 parámetros. Si no, se cierra la v0.2.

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

- **No se cumple el criterio en ninguna semilla.** Con el doble de somas, la dendrítica mejora +0,31 puntos de
  media; los MLP mejoran entre +0,85 y +1,50. Darle más salidas ayuda a todos, pero a la dendrítica es a la que menos.
- **Con la misma anchura y el mismo presupuesto, gana el MLP**: 95,5 % frente a 95,0 % con 32 unidades y 96,4 %
  frente a 95,3 % con 64.
- **El único duelo que gana la dendrítica** es contra el MLP de 32 unidades con los mismos píxeles (95,0 % frente a
  94,5 %). Pero ahí la dendrítica tiene un 56 % más de parámetros (4.970 frente a 3.190 de media).

**Conclusión de la v0.2:** en el control de unos 5.000 parámetros, el MLP disperso superó a la red dendrítica
evaluada con parches del mismo tipo, el mismo presupuesto y la misma anchura antes de la salida. La ventaja fue de
0,53 puntos porcentuales con 32 unidades y de 1,08 con 64. Con esto se cierra la v0.2.

## Instalación

Hace falta Python 3.10 o posterior y NumPy, nada más: el cálculo de gradientes, las capas y el entrenamiento están
escritos en el propio repositorio.

```powershell
git clone https://github.com/Lostmanu/dendrita.git
cd dendrita
python -m pip install -r requirements.txt
```

Ejecuta los comandos de este README desde la carpeta raíz del repositorio, la que crea `git clone`. En macOS y Linux
escribe `python3` en lugar de `python`; si pip responde `externally-managed-environment`, crea antes un entorno
virtual con `python3 -m venv .venv` y actívalo con `source .venv/bin/activate`. Node.js es opcional: solo lo usa la
prueba que comprueba que el navegador calcula lo mismo que Python, y sin él esa prueba se salta.

## Demo visual

Está publicada en <https://lostmanu.github.io/dendrita/>. En tu ordenador, abre `demo/index.html` con doble clic o
sírvela con

```powershell
python -m http.server 8000 --directory demo
```

y abre <http://localhost:8000>. Verás cómo avanza el entrenamiento: la frontera de decisión de Dendrita junto a la de
una red clásica de tamaño fijo con casi los mismos parámetros (189 frente a los 184 finales de Dendrita; una
instantánea cada 25 épocas), las ramas brotando en el diagrama y la
curva de pérdida con cada brote (▲) y cada poda (▼). Con la semilla por defecto la red solo brota (8 brotes, ninguna
poda), así que no verás ningún ▼. Los datos de la demo ya vienen en `demo/data.js`; para regenerarlos con otra
semilla, `python demo/make_demo.py --seed N`.

### Dibuja un número o una letra

En <https://lostmanu.github.io/dendrita/dibuja/> (o en local, `demo/dibuja/index.html`) dibujas con el ratón o el
dedo y la red adivina lo que es mientras dibujas. Tiene dos modos:

| Modo | Datos de entrenamiento | Red | Acierto en el examen |
|---|---|---|---|
| Dígitos | MNIST: 60.000 dígitos | 64 neuronas × 16 ramas | 97,3 % (10.000 dígitos) |
| Letras | EMNIST: 124.800 letras de la A a la Z (sin Ñ) | 128 neuronas × 24 ramas | 89,4 % (20.800 letras) |

En EMNIST cada clase junta la mayúscula y la minúscula, así que la red de letras no las distingue, y solo están las
26 letras del alfabeto inglés: no hay Ñ. Lo que más
confunde en el examen es la I con la L y la G con la Q. El tamaño de la red de letras se eligió comparando tres
tamaños en un 10 % apartado del entrenamiento, sin tocar el examen.

La página muestra la probabilidad de cada opción, el dibujo tal como lo ve la red y, si quieres, qué ramas se
activan. Todo el cálculo se hace en el navegador. Para volver a entrenar las redes:

```powershell
python demo/make_draw_model.py
```

```powershell
python demo/make_draw_model.py --conjunto letras
```

Sin más opciones, cada comando rehace la red publicada (dígitos: 64 neuronas × 16 ramas, 10 épocas; letras:
128 × 24, 12 épocas).

El segundo descarga EMNIST del NIST la primera vez (unos 562 MB, a `data/`). Los dos conjuntos preparan sus imágenes
de forma distinta: en MNIST el dígito ocupa una caja de 20 píxeles y se centra por su centro de masa; en EMNIST la
letra ocupa una caja de 24 y se centra por su recuadro. La página prepara tus dibujos igual que el conjunto del modo
elegido. Durante el entrenamiento las imágenes se desplazan al azar hasta 2 píxeles para tolerar dibujos mal
centrados. `tests/test_dibuja.py` comprueba que el código del navegador da las mismas probabilidades que Python.

## Uso

```python
from dendrita import Adam, Gardener, dendritic_net, fit, accuracy
from dendrita.data import spirals, train_test_split

X, y = spirals(1500, turns=3.0, noise=0.08, seed=0)
Xtr, ytr, Xte, yte = train_test_split(X, y, seed=0)

net = dendritic_net([2, 8, 8, 2], seed=0)            # 1 rama por neurona al empezar
opt = Adam(net.parameters(), lr=0.01)
jardinero = Gardener(net, opt, patience=40, sprouts=2)

fit(net, Xtr, ytr, epochs=3000, gardener=jardinero, verbose=500)
print(accuracy(net, Xte, yte), net.num_params())
print(net)                                            # ramas por neurona de cada capa
```

Ejemplo completo: `python examples/quickstart.py` (unos 5 segundos).

### Con dígitos escritos a mano (MNIST)

```powershell
python examples/mnist.py
```

La primera vez descarga MNIST (unos 11,6 MB) en `data/` y comprueba que los archivos son los oficiales. Entrena una
capa de 64 neuronas dendríticas, cada una con 16 ramas que miran parches de 4×4 píxeles. En cada época muestra el
acierto en un examen con 10.000 imágenes que la red no ha visto. Con los valores por defecto (5 épocas) tarda
alrededor de un minuto y llega a un 97 % de acierto. Al final dibuja en la terminal algunos dígitos del examen con lo
que la red dice que son. Se puede ajustar con `--epocas`, `--neuronas`, `--ramas` y `--semilla`.

## Qué hay dentro

| Archivo | Qué hace |
|---|---|
| `dendrita/tensor.py` | Motor autograd en modo inverso: suma, producto, matmul, tanh, logsumexp, producto por ejes… |
| `dendrita/nn.py` | `Linear`, `mlp()`, y la capa `DendriticLayer` (soma aditivo o multiplicativo) |
| `dendrita/growth.py` | El `Gardener`: detección de mesetas, brote guiado por gradiente y poda |
| `dendrita/optim.py` | `SGD` y `Adam`, que toleran que los parámetros cambien de tamaño al crecer |
| `dendrita/train.py` | `fit()` y `accuracy()`: el bucle de entrenamiento por lotes y la evaluación |
| `dendrita/data.py` | Conjuntos 2D sintéticos: espirales, tablero, anillos, lunas |
| `dendrita/receptive.py` | v0.2: ramas con campo receptivo (parches o píxeles al azar) y `SparseLinear` |
| `dendrita/mnist.py` | Lector de MNIST con descarga opcional y comprobación MD5 |
| `dendrita/emnist.py` | Lector de EMNIST (letras), con descarga opcional y comprobación SHA-256 |
| `demo/dibuja/` | Página «Dibuja un número o una letra» y redes exportadas |
| `benchmarks/compare.py` | Comparación justa contra un MLP con el mismo número de parámetros |
| `benchmarks/mnist_compare.py` | v0.2: dendritas con campo receptivo contra MLP denso y disperso en MNIST |
| `benchmarks/mnist_bottleneck.py` | v0.2: el último control, el del cuello de botella del soma |
| `demo/` | Visualización interactiva del entrenamiento |
| `examples/` | `quickstart.py` (espirales, con crecimiento) y `mnist.py` (dígitos escritos a mano) |
| `tests/` | Comprobación de cada gradiente contra diferencias finitas, crecimiento, poda y la página «Dibuja» |

```powershell
python -m unittest discover -s tests -v
python benchmarks/compare.py --seeds 5
python benchmarks/compare.py --seeds 5 --combine prod
```

Los scripts de `benchmarks/` y `demo/` sobrescriben los resultados y las redes publicados en el repositorio. Si solo
querías comprobarlos, `git checkout -- benchmarks demo` deja los archivos como estaban.

## Qué es nuevo y qué no

Ninguna pieza sale de la nada, y es mejor decirlo:

- **Neuronas con dendritas no lineales**: Poirazi, Brannon y Mel, *Pyramidal neuron as two-layer neural network*
  (Neuron, 2003); redes dendríticas artificiales y unidades *maxout* (Goodfellow et al., 2013).
- **Unidades multiplicativas**: las unidades *sigma-pi* y las redes de orden superior (Rumelhart, Hinton y McClelland,
  1986; Durbin y Rumelhart, 1989).
- **Redes que crecen y se podan**: Cascade-Correlation (Fahlman y Lebiere, 1990), NEAT (Stanley y Miikkulainen,
  2002), Net2Net (Chen et al., 2016), [NeST](https://arxiv.org/abs/1711.02017) (Dai, Yin y Jha, 2017), que hace crecer
  conexiones y neuronas guiándose por el gradiente y luego poda, y GradMax (Evci et al., 2022).
- **El criterio de brote**: [RigL](https://proceedings.mlr.press/v119/evci20a.html) (Evci et al., ICML 2020)
  redistribuye conexiones durante el entrenamiento con un número fijo de pesos activos y decide qué conexión nace
  mirando el gradiente de pesos que valen cero. Es esencialmente el mismo criterio que usa el jardinero.
- **Dendritas con entradas estructuradas**: [Chavlis y Poirazi, *Dendrites endow artificial neural networks with
  accurate, robust and parameter-efficient learning*](https://pmc.ncbi.nlm.nih.gov/articles/PMC11754790/) (Nature
  Communications, 2025).

Lo que añade Dendrita es modesto: aplica ese criterio de crecimiento **dentro de cada neurona** (ramas, no neuronas
ni conexiones sueltas), cada brote **preserva exactamente la función** (también con soma multiplicativo), y la poda
traslada el efecto de la rama al sesgo o a la escala. No he hecho una revisión bibliográfica exhaustiva, así que
tómalo como una exploración, no como un resultado establecido.

## Ideas para continuar

El proyecto está cerrado, pero si alguien quiere seguir, estas son las líneas que parecen más prometedoras:

- **Llevar el jardinero a donde sí hay ventaja**: hacer que un perceptrón disperso con parches decida dónde mirar
  (qué parches nacen y cuáles se podan) con presupuesto fijo, al estilo RigL. El criterio de brote ya existe.
- Acelerar el motor (float32, fusionar operaciones) o portar las capas a PyTorch para escalar.

## Datos y créditos

Dendrita no incluye los conjuntos de datos completos: `dendrita/mnist.py` y `dendrita/emnist.py` los descargan la
primera vez a `data/`, que no forma parte del repositorio.

- **MNIST** (dígitos), de Yann LeCun, Corinna Cortes y Christopher J. C. Burges, construido a partir de bases de datos
  del NIST. Referencia: Y. LeCun, L. Bottou, Y. Bengio y P. Haffner, «Gradient-based learning applied to document
  recognition», *Proceedings of the IEEE* 86(11): 2278–2324, 1998. La página original de MNIST ya no está disponible;
  según la [documentación de Keras](https://keras.io/api/datasets/mnist/), el copyright es de Yann LeCun y Corinna
  Cortes y el conjunto se distribuye bajo [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/deed.es).
  Dendrita lo descarga del espejo que usa torchvision y comprueba que los archivos son los originales.
- **EMNIST Letters** (letras), de Gregory Cohen, Saeed Afshar, Jonathan Tapson y André van Schaik: «EMNIST: an
  extension of MNIST to handwritten letters», [arXiv:1702.05373](https://arxiv.org/abs/1702.05373), 2017. Deriva de la
  [NIST Special Database 19](https://www.nist.gov/srd/nist-special-database-19). Fuente de los datos: National
  Institute of Standards and Technology (NIST). Dendrita lo descarga de la
  [página oficial de EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset).

**Imágenes incluidas en el repositorio.** `demo/dibuja/modelo.js` contiene 60 imágenes del conjunto de prueba de
MNIST, sin modificar, y `demo/dibuja/modelo_letras.js` contiene 60 del de EMNIST Letters, traspuestas (filas por
columnas) para dejarlas en la orientación normal. Sirven para el botón «Probar con…» de la página y para las pruebas.
No están cubiertas por la licencia MIT: conservan las condiciones de sus conjuntos de datos. Los pesos de esas dos
redes se obtuvieron entrenando con MNIST (60.000 imágenes) y EMNIST Letters (124.800).

**Tipografías.** Las páginas de la demo usan Archivo y Literata, con licencia SIL Open Font License 1.1, y las cargan
desde Google Fonts: al abrirlas, tu navegador las pide a los servidores de Google.

**Colores.** La conversión de OKLCH a RGB de las páginas usa las matrices de
[Oklab](https://bottosson.github.io/posts/oklab/), de Björn Ottosson.

## Licencia

El código y la documentación de Dendrita se publican con la licencia MIT (ver [LICENSE](LICENSE)). Quedan fuera las
imágenes de MNIST y EMNIST incluidas en `demo/dibuja/`, que conservan las condiciones de sus conjuntos de datos (ver
«Datos y créditos»).
