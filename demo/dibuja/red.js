/* Dendrita en el navegador: preparar un dibujo como un dígito de MNIST y predecir.
 *
 * Funciona igual en el navegador (window.DendritaRed) y en Node (module.exports),
 * para poder comprobarlo contra Python en tests/test_dibuja.py.
 */
(function (raiz) {
  "use strict";

  const LADO = 28;     // las imágenes de MNIST son de 28×28
  const CAJA = 20;     // y el dígito ocupa una caja de 20×20 dentro de ellas

  /**
   * Convierte la tinta de un dibujo (valores 0..1, fila a fila) en una imagen de 28×28
   * preparada como las del conjunto con el que aprendió la red. Se recorta el trazo, se
   * escala sin deformarlo para que su lado mayor mida `caja` píxeles y se centra:
   *   - MNIST (dígitos): caja de 20 y centro de masa en el centro (valores por defecto);
   *   - EMNIST (letras): caja de 24 y el centro del recuadro del trazo en el centro.
   * Devuelve null si no hay tinta.
   */
  function preparar(tinta, ancho, alto, opciones) {
    const caja = (opciones && opciones.caja) || CAJA;
    const centrar = (opciones && opciones.centrar) || "masa";
    let x0 = ancho, y0 = alto, x1 = -1, y1 = -1;
    for (let y = 0; y < alto; y++) {
      for (let x = 0; x < ancho; x++) {
        if (tinta[y * ancho + x] > 0.05) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
      }
    }
    if (x1 < 0) return null;
    const w = x1 - x0 + 1, h = y1 - y0 + 1;
    const escala = caja / Math.max(w, h);
    const bw = Math.max(1, Math.min(caja, Math.round(w * escala)));
    const bh = Math.max(1, Math.min(caja, Math.round(h * escala)));

    // Reescalado por media de áreas: cada píxel de la caja promedia los píxeles del dibujo que
    // caen bajo él (siempre al menos uno), así funciona tanto al reducir como al ampliar.
    const suma = new Float64Array(bw * bh);
    let maximo = 0;
    for (let ty = 0; ty < bh; ty++) {
      const sy0 = y0 + Math.floor(ty * h / bh), sy1 = Math.max(sy0 + 1, y0 + Math.ceil((ty + 1) * h / bh));
      for (let tx = 0; tx < bw; tx++) {
        const sx0 = x0 + Math.floor(tx * w / bw), sx1 = Math.max(sx0 + 1, x0 + Math.ceil((tx + 1) * w / bw));
        let s = 0;
        for (let y = sy0; y < sy1; y++) for (let x = sx0; x < sx1; x++) s += tinta[y * ancho + x];
        const v = s / ((sy1 - sy0) * (sx1 - sx0));
        suma[ty * bw + tx] = v;
        if (v > maximo) maximo = v;
      }
    }

    let dx, dy;
    if (centrar === "caja") {
      // EMNIST: el recuadro del trazo, centrado en la imagen
      dx = Math.round((LADO - bw) / 2); dy = Math.round((LADO - bh) / 2);
    } else {
      // MNIST: el centro de masa, en el centro de la imagen
      let masa = 0, cx = 0, cy = 0;
      for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
          const v = suma[y * bw + x];
          masa += v; cx += v * x; cy += v * y;
        }
      }
      cx /= masa; cy /= masa;
      dx = Math.round((LADO - 1) / 2 - cx); dy = Math.round((LADO - 1) / 2 - cy);
    }

    const imagen = new Float64Array(LADO * LADO);
    for (let y = 0; y < bh; y++) {
      for (let x = 0; x < bw; x++) {
        const X = x + dx, Y = y + dy;
        if (X >= 0 && X < LADO && Y >= 0 && Y < LADO) imagen[Y * LADO + X] = suma[y * bw + x] / maximo;
      }
    }
    return imagen;
  }

  /**
   * Pasa una imagen de 28×28 (valores 0..1) por la red exportada en modelo.js.
   * Devuelve las probabilidades de cada dígito y la activación de cada neurona y rama.
   */
  function predecir(m, imagen) {
    const K = m.neuronas, B = m.ramas, P = m.parche, F = P * P;
    const somas = new Float64Array(K), ramas = new Float64Array(K * B);
    for (let k = 0; k < K; k++) {
      let a = m.b[k];
      for (let b = 0; b < B; b++) {
        const kb = k * B + b;
        if (!m.mask[kb]) continue;
        const y0 = m.esquinas[2 * kb], x0 = m.esquinas[2 * kb + 1];
        let z = m.c[kb];
        for (let dy = 0; dy < P; dy++) {
          for (let dx = 0; dx < P; dx++) z += imagen[(y0 + dy) * LADO + x0 + dx] * m.W[kb * F + dy * P + dx];
        }
        const h = z > 0 ? z : 0;          // rama: ReLU
        ramas[kb] = h;
        a += m.g[kb] * h;
      }
      somas[k] = a > 0 ? a : 0;           // soma: ReLU
    }
    const L = m.bout.length;              // 10 dígitos o 26 letras
    const logits = new Float64Array(L);
    let mayor = -Infinity;
    for (let j = 0; j < L; j++) {
      let z = m.bout[j];
      for (let k = 0; k < K; k++) z += somas[k] * m.Wout[k * L + j];
      logits[j] = z;
      if (z > mayor) mayor = z;
    }
    let total = 0;
    const probabilidades = Array.from(logits, z => { const e = Math.exp(z - mayor); total += e; return e; })
      .map(e => e / total);
    return { probabilidades, somas, ramas };
  }

  /** Bytes en base64 (como se guardan los ejemplos) → imagen de 28×28 con valores 0..1. */
  function desdeBase64(b64) {
    const texto = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
    const imagen = new Float64Array(texto.length);
    for (let i = 0; i < texto.length; i++) imagen[i] = texto.charCodeAt(i) / 255;
    return imagen;
  }

  const api = { LADO, CAJA, preparar, predecir, desdeBase64 };
  raiz.DendritaRed = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
