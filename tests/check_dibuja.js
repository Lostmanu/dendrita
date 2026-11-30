// Ejecuta las redes exportadas con el código del navegador (demo/dibuja/red.js) y
// compara sus probabilidades con las que calculó Python al exportarlas.
// Lo usa tests/test_dibuja.py; también se puede ejecutar con:  node tests/check_dibuja.js
"use strict";
const fs = require("fs");
const path = require("path");
globalThis.window = globalThis;
const dir = path.join(__dirname, "..", "demo", "dibuja");
const red = require(path.join(dir, "red.js"));

const modelos = { digitos: ["modelo.js", "DENDRITA_DIGITOS"], letras: ["modelo_letras.js", "DENDRITA_LETRAS"] };
const resultado = {};
for (const [nombre, [archivo, variable]] of Object.entries(modelos)) {
  if (!fs.existsSync(path.join(dir, archivo))) continue;
  require(path.join(dir, archivo));
  const m = globalThis[variable];
  const prep = m.preparacion || { caja: 20, centrar: "masa" };
  let peor = 0;
  for (const caso of m.comprobacion) {
    const { probabilidades } = red.predecir(m, red.desdeBase64(caso.pixeles));
    probabilidades.forEach((p, j) => { peor = Math.max(peor, Math.abs(p - caso.probabilidades[j])); });
  }
  // Los ejemplos del examen ya vienen preparados; volver a prepararlos como un dibujo no debería
  // cambiar casi nunca la predicción (comprueba que preparar() imita bien al conjunto).
  const argmax = p => p.indexOf(Math.max(...p));
  let iguales = 0, aciertos = 0;
  for (const e of m.ejemplos) {
    const img = red.desdeBase64(e.pixeles);
    const a = argmax(red.predecir(m, img).probabilidades);
    if (a === e.etiqueta) aciertos++;
    if (a === argmax(red.predecir(m, red.preparar(img, 28, 28, prep)).probabilidades)) iguales++;
  }
  resultado[nombre] = { diferencia_maxima: peor, ejemplos: m.ejemplos.length, aciertos, iguales_tras_preparar: iguales };
}
console.log(JSON.stringify(resultado));
