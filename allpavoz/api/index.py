"""Punto de entrada de Vercel (función Python). Reutiliza la misma API que corre en local."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backend.main import app  # noqa: E402,F401  (Vercel busca la variable "app")
