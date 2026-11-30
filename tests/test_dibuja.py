"""La página «Dibuja» calcula lo mismo que Python (se salta si no hay Node)."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


@unittest.skipIf(shutil.which("node") is None, "Node no está instalado")
class DibujaTest(unittest.TestCase):
    def test_browser_networks_match_python(self):
        salida = subprocess.run(["node", str(RAIZ / "tests" / "check_dibuja.js")],
                                capture_output=True, text=True, check=True, timeout=120)
        resultados = json.loads(salida.stdout)
        self.assertIn("digitos", resultados)
        for nombre, r in resultados.items():
            with self.subTest(red=nombre):
                self.assertLess(r["diferencia_maxima"], 1e-5)          # mismas probabilidades que Python
                minimo = 0.9 if nombre == "digitos" else 0.75           # las letras son más difíciles
                self.assertGreaterEqual(r["aciertos"], minimo * r["ejemplos"])
                self.assertGreaterEqual(r["iguales_tras_preparar"], 0.85 * r["ejemplos"])


if __name__ == "__main__":
    unittest.main()
