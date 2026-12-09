# AllpaVoz 3K · detalles del backend

- `backend/services/forecast_provider.py`: **Capa 1**. `SnapshotProvider` (pronóstico real precalculado del modelo v5_v3, con actualización remota opcional desde GitHub),
  `MockAndeanProvider` (simulador para ensayar escenarios) y `get_provider()` (variable `ALLPAVOZ_PROVIDER`).
- `backend/services/agronomy_engine.py`: **Capa 2**. Helada negra/blanca, siembra y Plan B, fumigar y regar, boletín ES/quechua.
- `backend/main.py`: API FastAPI (`/api/health`, `/api/home`, `/api/sowing/advice`, `/api/topography`, `/api/radio/bulletin`,
  `/api/crops/overview`, `/api/community/*`, `/api/grid/compare`, `/api/predict-live`, `/api/demo/scenario`).
- `backend/data/snapshot.json`: salida del modelo (T, HR y viento, 48 h, 70×35). Formato en `app/export_snapshot.py` del repo.
- Quechua ancashino: texto **referencial**, debe validarse con hablantes de la zona antes de difundirse por radio.

Arranque en la PC: ver `../README.md`.
