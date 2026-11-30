"""La página «Dibuja un número» calcula lo mismo que Python (se salta si no hay Node)."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


@unittest.skipIf(shutil.which("node") is None, "Node no está instalado")
class DibujaTest(unittest.TestCase):
    def test_browser_network_matches_python(self):
        salida = subprocess.run(["node", str(RAIZ / "tests" / "check_dibuja.js")],
                                capture_output=True, text=True, check=True, timeout=60)
        r = json.loads(salida.stdout)
        self.assertLess(r["diferencia_maxima"], 1e-5)          # mismas probabilidades que Python
        self.assertGreaterEqual(r["aciertos"], 0.9 * r["ejemplos"])
        self.assertGreaterEqual(r["iguales_tras_preparar"], 0.9 * r["ejemplos"])


if __name__ == "__main__":
    unittest.main()
