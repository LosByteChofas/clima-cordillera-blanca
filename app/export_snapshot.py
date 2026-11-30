"""Exporta el pronóstico real de 48 h del ensamble v5_v3 a app/static/snapshot.json
para despliegues estáticos ultrarrápidos (p. ej. Vercel sin backend PyTorch).

Uso:
    python app/export_snapshot.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parent
RAIZ = APP_DIR.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from app.motor_clima import MODEL_TAG, QUECHUA_TEXTS, ClimateEngine  # noqa: E402


def main():
    eng = ClimateEngine(target_hours=48)
    st = eng.ensure_forecast(force_refresh=False)

    Y = st["Y_ia"]   # (H, 70, 35, 4) -> RH, T(K), U, V
    G = st["Y_gfs"]  # (H, 70, 35, 4)

    payload = {
        "meta": {
            "model": MODEL_TAG,
            "checkpoints": 54,
            "kaggle_score": 0.51879,
            "device": f"{st['device']} (snapshot v5_v3)",
            "infer_sec": round(float(st["infer_sec"]), 2),
            "computed_at": st["computed_at"],
            "horizon_hours": int(len(st["times"])),
        },
        "shape": [int(len(st["times"])), 70, 35],
        "times_utc": [str(t) for t in st["times"]],
        "lats": np.round(eng.static["wrf_lats"], 4).tolist(),
        "lons": np.round(eng.static["wrf_lons"], 4).tolist(),
        "dem": np.round(eng.static["dem"], 0).astype(int).tolist(),
        "zones": eng.zones,
        "texts": QUECHUA_TEXTS,
        # Empaquetado entero x10 para transferencia < 500 KB gzip en CDN
        "ia_tc10": np.round((Y[..., 1] - 273.15) * 10.0).astype(int).ravel().tolist(),
        "ia_rh": np.round(np.clip(Y[..., 0], 0.0, 100.0)).astype(int).ravel().tolist(),
        "ia_ws10": np.round(np.hypot(Y[..., 2], Y[..., 3]) * 10.0).astype(int).ravel().tolist(),
        "gfs_tc10": np.round((G[..., 1] - 273.15) * 10.0).astype(int).ravel().tolist(),
        "gfs_rh": np.round(np.clip(G[..., 0], 0.0, 100.0)).astype(int).ravel().tolist(),
        "gfs_ws10": np.round(np.hypot(G[..., 2], G[..., 3]) * 10.0).astype(int).ravel().tolist(),
    }

    out_path = APP_DIR / "static" / "snapshot.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    print(f"Exportado {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
