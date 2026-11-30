"""Servidor FastAPI para ChacraClima 3K (Los ByteChofas · Hackathon IA PUCP 2026).

Sirve la API de inferencia microclimática (ensamble v5_v3 · 54 checkpoints)
y la interfaz PWA Mobile-First / Bento Grid en http://localhost:8000.

Uso:
    python app/main.py
"""
from __future__ import annotations

import argparse
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parent
RAIZ = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"

if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from app.motor_clima import MODEL_TAG, ClimateEngine  # noqa: E402

engine: ClimateEngine | None = None


def get_engine() -> ClimateEngine:
    global engine
    if engine is None:
        engine = ClimateEngine(target_hours=48)
    return engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    eng = get_engine()
    try:
        eng.ensure_forecast(force_refresh=False)
    except Exception as exc:
        print(f"[ChacraClima 3K] Aviso al precalentar pronóstico: {exc}", flush=True)
    yield


app = FastAPI(
    title="ChacraClima 3K · Los ByteChofas",
    description="Downscaling GFS 27 km -> WRF 3 km para alertas agrícolas en la Cordillera Blanca.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _resolve_point(
    eng: ClimateEngine,
    zone_id: Optional[str],
    row: Optional[int],
    col: Optional[int],
) -> tuple[int, int, Optional[str], Optional[str]]:
    if zone_id:
        for z in eng.zones:
            if z["id"] == zone_id:
                return z["row"], z["col"], z["name"], z["crops"]
    if row is not None and col is not None:
        return int(row), int(col), None, None
    default_z = eng.zones[0]
    return default_z["row"], default_z["col"], default_z["name"], default_z["crops"]


@app.get("/", include_in_schema=False)
async def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/manifest.webmanifest", include_in_schema=False)
async def serve_manifest():
    return FileResponse(
        str(STATIC_DIR / "manifest.webmanifest"),
        media_type="application/manifest+json",
    )


@app.get("/sw.js", include_in_schema=False)
async def serve_sw():
    return FileResponse(
        str(STATIC_DIR / "sw.js"),
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/"},
    )


@app.get("/api/health")
async def health():
    eng = get_engine()
    state = eng.ensure_forecast(force_refresh=False)
    return {
        "status": "ok",
        "model": MODEL_TAG,
        "checkpoints": 54,
        "kaggle_score": 0.51879,
        "device": state["device"],
        "infer_sec": round(state["infer_sec"], 2),
        "computed_at": state["computed_at"],
        "offline_fallback": state["offline_fallback"],
    }


@app.get("/api/bootstrap")
async def bootstrap(
    zone_id: Optional[str] = Query("huaraz"),
    row: Optional[int] = Query(None, ge=0, le=69),
    col: Optional[int] = Query(None, ge=0, le=34),
    lang: str = Query("es"),
    variable: str = Query("tmin"),
):
    eng = get_engine()
    r, c, name, crops = _resolve_point(eng, zone_id, row, col)
    try:
        forecast = eng.analyze_point(r, c, lang=lang, zone_name=name, zone_crops=crops)
        map_payload = eng.get_map_payload(hour_idx=None, variable=variable)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Error calculando pronóstico: {exc}") from exc
    return JSONResponse({
        "forecast": forecast,
        "map": map_payload,
    })


@app.get("/api/forecast")
async def forecast_point(
    zone_id: Optional[str] = Query(None),
    row: Optional[int] = Query(None, ge=0, le=69),
    col: Optional[int] = Query(None, ge=0, le=34),
    lang: str = Query("es"),
):
    eng = get_engine()
    r, c, name, crops = _resolve_point(eng, zone_id, row, col)
    try:
        return eng.analyze_point(r, c, lang=lang, zone_name=name, zone_crops=crops)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Error consultando punto: {exc}") from exc


@app.get("/api/map")
async def map_grid(
    hour_idx: Optional[int] = Query(None, ge=0, le=47),
    variable: str = Query("tmin"),
):
    eng = get_engine()
    try:
        return eng.get_map_payload(hour_idx=hour_idx, variable=variable)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Error generando mapa: {exc}") from exc


@app.post("/api/refresh")
async def refresh_forecast():
    eng = get_engine()
    try:
        state = eng.ensure_forecast(force_refresh=True)
        return {
            "refreshed": True,
            "computed_at": state["computed_at"],
            "device": state["device"],
            "infer_sec": round(state["infer_sec"], 2),
            "offline_fallback": state["offline_fallback"],
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"No se pudo refrescar GFS: {exc}") from exc


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="ChacraClima 3K · Servidor Web PWA")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()

    print(
        f"\n  ChacraClima 3K · Los ByteChofas\n"
        f"  Modelo: {MODEL_TAG} (54 checkpoints)\n"
        f"  Abre en tu navegador: http://{args.host}:{args.port}\n",
        flush=True,
    )
    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
