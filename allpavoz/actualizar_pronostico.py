"""Actualiza el pronóstico que muestra AllpaVoz 3K con un snapshot.json nuevo del modelo.

Uso (desde la raíz del repo o desde esta carpeta):
    python allpavoz/actualizar_pronostico.py                      # toma app/static/snapshot.json
    python allpavoz/actualizar_pronostico.py ruta/a/snapshot.json

El snapshot lo genera el motor del equipo (modelo v5_v3 + GFS de Open-Meteo):
    python app/export_snapshot.py
Este script lo valida (grilla 70x35, horas seguidas, cobertura de hoy) y lo copia a
app/backend/data/snapshot.json. No ejecuta el modelo ni descarga nada.
"""
from __future__ import annotations

import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "app" / "backend"))

from services.forecast_provider import SnapshotProvider  # noqa: E402

DESTINO = AQUI / "app" / "backend" / "data" / "snapshot.json"


def main() -> int:
    if len(sys.argv) > 1:
        origen = Path(sys.argv[1])
    else:
        origen = next((p for p in (AQUI.parent / "app" / "static" / "snapshot.json", Path("app/static/snapshot.json")) if p.exists()), None)
    if origen is None or not origen.exists():
        print("No encuentro snapshot.json. Genera uno con `python app/export_snapshot.py` o pasa la ruta como argumento.")
        return 1
    try:
        p = SnapshotProvider(origen)  # valida forma, grilla y horas
    except Exception as e:  # noqa: BLE001
        print(f"El snapshot no es válido: {e}")
        return 1
    ahora = datetime.now(timezone.utc)
    h = p.health()
    print(f"Modelo: {h['model']} · {h['checkpoints']} redes · Kaggle {h['kaggle_score']}")
    print(f"Emitido: {h['issued_peru']} (Perú) · cubre hasta {p.times[-1]:%Y-%m-%d %H:00} UTC · {len(p.times)} h")
    if p.stale:
        print("AVISO: este snapshot ya no cubre la hora actual. La app lo mostrará como archivo, con aviso. Genera uno nuevo.")
    else:
        print(f"OK: cubre la hora actual ({ahora:%Y-%m-%d %H:%M} UTC).")
    if origen.resolve() != DESTINO.resolve():
        shutil.copyfile(origen, DESTINO)
    print(f"Copiado a {DESTINO.relative_to(AQUI.parent) if AQUI.parent in DESTINO.parents else DESTINO}")
    print("Para publicarlo: git add allpavoz/app/backend/data/snapshot.json, commit y push (Vercel vuelve a desplegar).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
