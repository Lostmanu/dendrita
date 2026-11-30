// Ejecuta la red exportada con el código del navegador (demo/dibuja/red.js) y
// compara sus probabilidades con las que calculó Python al exportarla.
// Lo usa tests/test_dibuja.py; también se puede ejecutar con:  node tests/check_dibuja.js
"use strict";
const path = require("path");
globalThis.window = globalThis;
require(path.join(__dirname, "..", "demo", "dibuja", "modelo.js"));
const red = require(path.join(__dirname, "..", "demo", "dibuja", "red.js"));

const m = globalThis.DENDRITA_DIGITOS;
let peor = 0;
for (const caso of m.comprobacion) {
  const { probabilidades } = red.predecir(m, red.desdeBase64(caso.pixeles));
  probabilidades.forEach((p, j) => { peor = Math.max(peor, Math.abs(p - caso.probabilidades[j])); });
}

// Los ejemplos de MNIST ya vienen preparados; volver a prepararlos no debería cambiar casi nada la predicción.
let iguales = 0;
for (const e of m.ejemplos) {
  const img = red.desdeBase64(e.pixeles);
  const a = red.predecir(m, img).probabilidades, b = red.predecir(m, red.preparar(img, 28, 28)).probabilidades;
  if (a.indexOf(Math.max(...a)) === b.indexOf(Math.max(...b))) iguales++;
}
const aciertos = m.ejemplos.filter(e => {
  const p = red.predecir(m, red.desdeBase64(e.pixeles)).probabilidades;
  return p.indexOf(Math.max(...p)) === e.etiqueta;
}).length;
console.log(JSON.stringify({ diferencia_maxima: peor, ejemplos: m.ejemplos.length, aciertos, iguales_tras_preparar: iguales }));
