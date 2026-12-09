"""AllpaVoz 3K - API (FastAPI) + servidor del frontend PWA.

Ejecutar desde la carpeta allpavoz/:
    python -m pip install -r requirements.txt
    python -m uvicorn app.backend.main:app --port 8000
También funciona:  cd app/backend && uvicorn main:app --port 8000

Capa 1: el pronóstico lo entrega un proveedor (services/forecast_provider.py): el resultado guardado del modelo del equipo
(SnapshotProvider) o un simulador (MockAndeanProvider). Se elige con ALLPAVOZ_PROVIDER sin tocar esta API ni el frontend.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from urllib.parse import quote, unquote
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from fastapi import FastAPI, HTTPException, Query, Request, Response  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.middleware.gzip import GZipMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import schemas as S  # noqa: E402
from services import agronomy_engine as E  # noqa: E402
from services.forecast_provider import SCENARIOS, BaseForecastProvider, ForecastBundle, get_mock_provider, get_provider, remote_status  # noqa: E402

VERSION = "1.4.0-snapshot"
FRONTEND = (HERE.parent / "frontend").resolve()
HORIZON_H = 120
DATA_DIR = HERE / "data"
# En Vercel cada petición puede caer en una instancia distinta y el disco es de solo lectura:
# el estado de la demo (escenario elegido, avisos de la comunidad) viaja en cookies del visitante.
SERVERLESS = bool(os.getenv("VERCEL") or os.getenv("ALLPAVOZ_SERVERLESS"))
_scn_ctx: contextvars.ContextVar = contextvars.ContextVar("allpavoz_scn", default=None)
_own_ctx: contextvars.ContextVar = contextvars.ContextVar("allpavoz_own", default=None)
COOKIE_AGE = 60 * 60 * 24

app = FastAPI(title="AllpaVoz 3K API", version=VERSION,
              description="Pronóstico 3 km del Callejón de Huaylas para decisiones de campo (modelo v5_v3 precalculado; simulador para demostrar escenarios).")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.add_middleware(GZipMiddleware, minimum_size=1500)


@app.middleware("http")
async def no_store_api(request: Request, call_next):
    t1 = _scn_ctx.set(None)
    t2 = _own_ctx.set(None)
    try:
        sc = request.cookies.get("apv_scn")
        if sc in SCENARIOS or sc == "real":
            _scn_ctx.set(sc)
        raw = request.cookies.get("apv_c")
        if raw and SERVERLESS:
            try:
                own = json.loads(unquote(raw))
                _own_ctx.set([x for x in own if isinstance(x, dict) and {"id", "district", "observation", "ts_utc"} <= set(x)][-12:])
            except Exception:
                pass
        resp = await call_next(request)
    finally:
        _scn_ctx.reset(t1)
        _own_ctx.reset(t2)
    if request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    elif request.url.path in ("/sw.js", "/index.html", "/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


# ------------------------------------------------------------------ contexto compartido
def provider() -> BaseForecastProvider:
    """Proveedor por defecto: el pronóstico real precalculado (o el simulador si no hay snapshot)."""
    return get_provider()


def now_utc() -> datetime:
    """Reloj real (comunidad, marcas de tiempo, /api/health)."""
    return datetime.now(timezone.utc)


def cur_provider() -> BaseForecastProvider:
    """Proveedor de ESTE visitante: si eligió un escenario de simulación, usa el simulador; si no, el por defecto."""
    base = provider()
    if base.kind != "simulado" and _scn_ctx.get() in SCENARIOS:
        return get_mock_provider()
    return base


def ref_now() -> datetime:
    """Instante del que habla la app ("hoy", "esta noche"): el reloj real, o la hora de emisión si el snapshot caducó."""
    return cur_provider().reference_now()


def active_scenario() -> Optional[str]:
    p = cur_provider()
    if p.kind == "simulado":
        return _scn_ctx.get() or p.scenario
    return "real"


def scenario_options() -> list[str]:
    return list(SCENARIOS) if provider().kind == "simulado" else ["real", *SCENARIOS]


def bundle() -> ForecastBundle:
    p = cur_provider()
    sc = _scn_ctx.get() if p.kind == "simulado" else None
    return p.forecast(HORIZON_H, scenario=sc) if sc else p.forecast(HORIZON_H)


def source_info() -> S.SourceInfo:
    p = cur_provider()
    h = p.health()
    if h["live"]:
        label = "En vivo: Open-Meteo GFS + modelo"
    elif h["kind"] == "precalculado":
        label = f"Modelo {h.get('model')} · precalculado" + (" (archivo)" if h.get("stale") else "")
    else:
        label = "Simulación para demostrar escenarios"
    return S.SourceInfo(provider=h["provider"], kind=h["kind"], live=bool(h["live"]), label=label, detail=h["detail"],
                        scenario=active_scenario(), stale=bool(h.get("stale", False)), issued_peru=h.get("issued_peru"),
                        model=h.get("model"), checkpoints=h.get("checkpoints"), kaggle_score=h.get("kaggle_score"))


def parse_cell(cell: Optional[str]) -> Optional[tuple[int, int]]:
    if cell in (None, ""):
        return None
    try:
        a, b = [int(x) for x in cell.split(",")]
    except Exception:
        raise HTTPException(422, "cell debe ser 'fila,columna' (por ejemplo 27,18)")
    if not (0 <= a < 70 and 0 <= b < 35):
        raise HTTPException(422, "cell fuera de la grilla 70x35")
    return a, b


def resolve(district: str, cell: Optional[str], b: ForecastBundle) -> tuple[dict, str, int, int, S.Location]:
    d = E.DISTRICTS.get(district)
    if not d:
        raise HTTPException(404, f"Distrito desconocido: {district}. Opciones: {', '.join(E.DISTRICTS)}")
    c = parse_cell(cell)
    if c:
        i, j = c
        custom = True
        # Con un cuadro elegido (toque en el mapa o GPS) todo se mide desde ESE cuadro, no desde el centro del distrito:
        # distancias y direcciones de las zonas sugeridas y la altura con que se juzga cada cultivo.
        d = {**d, "lat": float(b.terrain.lats[i]), "lon": float(b.terrain.lons[j]), "alt": int(b.terrain.dem[i, j])}
    else:
        i, j = b.terrain.anchor_cell(d["lat"], d["lon"], d["alt"])
        custom = False
    loc = S.Location(district_id=district, district=d["name"], lat=round(float(b.terrain.lats[i]), 4),
                     lon=round(float(b.terrain.lons[j]), 4), town_alt_m=int(d["alt"]), cell=(i, j),
                     cell_alt_m=int(b.terrain.dem[i, j]), custom=custom)
    return d, d["crop"], i, j, loc


def crop_or_400(crop: Optional[str], default: str) -> str:
    c = crop or default
    if c not in E.CROPS:
        raise HTTPException(400, f"Cultivo desconocido: {c}. Opciones: {', '.join(E.CROPS)}")
    return c


# ------------------------------------------------------------------ comunidad ("Waze del Campo")
class CommunityStore:
    """Avisos de agricultores. Persistencia simple en JSON; los ejemplos de demostración no se guardan."""

    WINDOW_H = 24

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.items: list[dict] = []
        self.demo: list[dict] = []
        try:
            if path.exists():
                self.items = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            self.items = []

    @staticmethod
    def fresh(x: dict, hours: int = 24) -> bool:
        try:
            return datetime.fromisoformat(x["ts_utc"]) >= now_utc() - timedelta(hours=hours)
        except Exception:
            return False

    def _pool(self, include_demo: bool) -> list[dict]:
        items = list(self.items)
        seen = {x.get("client_id") or x["id"] for x in items}
        items += [x for x in (_own_ctx.get() or []) if (x.get("client_id") or x["id"]) not in seen]
        return items + (list(self.demo) if include_demo else [])

    def seed_demo(self) -> None:
        now = now_utc()
        plan = {"huaraz": (4, 1, 0), "carhuaz": (1, 2, 0), "yungay": (0, 3, 0), "caraz": (0, 4, 0), "recuay": (6, 0, 2),
                "catac": (5, 0, 3)}
        rng = np.random.default_rng(7)
        for did, (h, n, dn) in plan.items():
            for obs, count in (("helo", h), ("no_helo", n), ("dano_hojas", dn)):
                for _ in range(count):
                    self.demo.append({"id": uuid.uuid4().hex[:10], "district": did, "observation": obs, "crop": None,
                                      "ts_utc": (now - timedelta(minutes=int(rng.integers(30, 600)))).isoformat(), "demo": True})

    def add(self, item: dict) -> str:
        """Un aviso por teléfono (client_id) y distrito en 24 h: repetir lo mismo no suma y cambiar de respuesta reemplaza el aviso anterior.
        Devuelve "created", "replaced" o "duplicate"."""
        with self.lock:
            cid, dist = item.get("client_id"), item["district"]
            prev = [x for x in self.items if cid and x.get("client_id") == cid and x["district"] == dist and self.fresh(x)]
            if prev and all(x["observation"] == item["observation"] for x in prev):
                return "duplicate"
            self.items = [x for x in self.items if not any(x is y for y in prev) and self.fresh(x, 24 * 7)] + [item]
            self.items = self.items[-2000:]
            try:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.items, ensure_ascii=False), encoding="utf-8")
                tmp.replace(self.path)
            except OSError:  # disco de solo lectura (Vercel): queda en memoria y en la cookie del visitante
                pass
            return "replaced" if prev else "created"

    def tally(self, district: str, include_demo: bool) -> S.Tally:
        cut = now_utc() - timedelta(hours=self.WINDOW_H)
        pool = self._pool(include_demo)
        sel = [x for x in pool if x["district"] == district and datetime.fromisoformat(x["ts_utc"]) >= cut]
        c = lambda o: sum(1 for x in sel if x["observation"] == o)
        return S.Tally(district=district, helo=c("helo"), no_helo=c("no_helo"), dano_hojas=c("dano_hojas"), total=len(sel),
                       window_hours=self.WINDOW_H, demo_included=include_demo and any(x.get("demo") for x in sel))

    def recent(self, district: str, include_demo: bool, n: int = 6) -> list[dict]:
        pool = self._pool(include_demo)
        sel = sorted([x for x in pool if x["district"] == district and self.fresh(x)], key=lambda x: x["ts_utc"], reverse=True)[:n]
        now = now_utc()
        out = []
        for x in sel:
            mins = int((now - datetime.fromisoformat(x["ts_utc"])).total_seconds() // 60)
            out.append({"observation": x["observation"], "ago": f"hace {mins // 60} h" if mins >= 90 else f"hace {mins} min",
                        "demo": bool(x.get("demo"))})
        return out


try:
    DATA_DIR.mkdir(exist_ok=True)
except OSError:
    pass
store = CommunityStore(DATA_DIR / "community.json")
if provider().kind == "simulado":
    store.seed_demo()


def include_demo() -> bool:
    return provider().kind == "simulado"


# ------------------------------------------------------------------ endpoints
@app.get("/api/health", response_model=S.Health, tags=["sistema"])
def health():
    h = {**provider().health(), "remote": remote_status()}
    n = now_utc()
    return S.Health(status="ok" if h.get("ok") else "degradado", version=VERSION, time_utc=n.strftime("%Y-%m-%d %H:%M UTC"),
                    time_peru=E.peru(n).strftime("%Y-%m-%d %H:%M (Perú, UTC-5)"), provider=h, horizon_hours=HORIZON_H,
                    grid_wrf=[70, 35], grid_gfs=[17, 13], variables=["RH %", "T K", "U m/s", "V m/s"],
                    layers=["Capa 1: IA meteorológica (27 km a 3 km)", "Capa 2: motor agronómico (decisiones de campo)"])


@app.get("/api/districts", response_model=S.DistrictsOut, tags=["catálogo"])
def districts():
    b = bundle()
    out = []
    for did, d in E.DISTRICTS.items():
        i, j = b.terrain.anchor_cell(d["lat"], d["lon"], d["alt"])
        out.append(S.District(id=did, name=d["name"], lat=d["lat"], lon=d["lon"], alt_m=d["alt"], cell=(i, j),
                              cell_alt_m=int(b.terrain.dem[i, j]), default_crop=d["crop"]))
    crops = [S.Crop(id=k, name=v["name"], short=v["short"], crit_c=v["crit_c"], alt_range=list(v["alt"])) for k, v in E.CROPS.items()]
    return S.DistrictsOut(districts=out, crops=crops)


@app.get("/api/home", response_model=S.HomeOut, tags=["agricultor"])
def home(district: str = "huaraz", cell: Optional[str] = None, crop: Optional[str] = None):
    b = bundle()
    d, dcrop, i, j, loc = resolve(district, cell, b)
    cid = crop_or_400(crop, dcrop)
    n = ref_now()
    h = E.home(b, i, j, cid, n, d["lat"], d["lon"])
    voice = E.home_voice(h, d["name"])
    if source_info().stale:
        p_ = E.peru(n)
        voice = {"es": f"Atención: este aviso sale del pronóstico del {p_.day} de {E.MESES[p_.month - 1]}, no del de hoy. " + voice["es"]}
    nxt = E.future_nights(b, n, 1)
    extras = {"outlook": E.outlook_48h(b, i, j, n),
              "downscale": (None if cur_provider().kind == "simulado" or not nxt else E.model_vs_gfs(b, nxt[0], i, j)),
              "reminders": E.reminders_for(h, now_utc()), "share_text": E.share_text(h, d["name"], n)}
    return S.HomeOut(location=loc, source=source_info(), generated_at_utc=n.strftime("%Y-%m-%dT%H:%M:%SZ"), voice=voice, **extras, **h)


@app.get("/api/crops/overview", response_model=S.CropsOverviewOut, tags=["agricultor"])
def crops_overview(district: str = "huaraz", cell: Optional[str] = None):
    b = bundle()
    d, _dcrop, i, j, loc = resolve(district, cell, b)
    rows = E.crops_overview(b, i, j, ref_now(), d["lat"], d["lon"], d["alt"])
    return S.CropsOverviewOut(location=loc, source=source_info(), crops=[S.CropRow(**r) for r in rows])


@app.get("/api/sowing/advice", response_model=S.SowingOut, tags=["agricultor"])
def sowing_advice(district: str = "huaraz", cell: Optional[str] = None, crop: Optional[str] = None):
    b = bundle()
    d, dcrop, i, j, loc = resolve(district, cell, b)
    cid = crop_or_400(crop, dcrop)
    r = E.sowing_advice(b, i, j, cid, ref_now(), d["lat"], d["lon"], d["alt"])
    dec = r["decision"]
    voice = {"es": f"{dec['headline']}. {dec['detail']}"}
    return S.SowingOut(location=loc, source=source_info(), voice=voice, **r)


@app.get("/api/topography", response_model=S.TopographyOut, tags=["agricultor"])
def topography(district: str = "huaraz", cell: Optional[str] = None, crop: Optional[str] = None,
               night: Optional[int] = Query(default=None, ge=0, le=3)):
    b = bundle()
    d, dcrop, i, j, loc = resolve(district, cell, b)
    cid = crop_or_400(crop, dcrop)
    t = E.topography(b, cid, ref_now(), d["lat"], d["lon"], i, j, night)
    T = b.terrain
    return S.TopographyOut(location=loc, source=source_info(), lats=np.round(T.lats, 4).tolist(), lons=np.round(T.lons, 4).tolist(),
                           dem=np.round(T.dem).astype(int).flatten().tolist(), slope=np.round(T.slope, 1).flatten().tolist(),
                           tpi=np.round(T.tpi7).astype(int).flatten().tolist(), shape=[70, 35], **{k: v for k, v in t.items() if k != "terrain_cells"})


def _who(body: S.ConfirmIn, request: Request) -> str:
    """Identidad del teléfono: el id que guarda la app; sin él, una huella de IP y navegador (no se puede votar de nuevo omitiéndolo)."""
    if body.client_id:
        return body.client_id
    fp = f"{request.client.host if request.client else ''}|{request.headers.get('user-agent', '')}"
    return "anon-" + hashlib.sha1(fp.encode("utf-8", "ignore")).hexdigest()[:12]


COMMUNITY_NOTE = "Son avisos de vecinos, sin verificar: cuenta un solo aviso por teléfono y no se usan como estadística ni cambian el pronóstico."


@app.post("/api/community/confirm", response_model=S.ConfirmOut, tags=["comunidad"])
def community_confirm(body: S.ConfirmIn, request: Request, response: Response):
    if body.district not in E.DISTRICTS:
        raise HTTPException(404, f"Distrito desconocido: {body.district}")
    item = {"id": uuid.uuid4().hex[:10], "district": body.district, "observation": body.observation, "crop": body.crop,
            "cell": list(body.cell) if body.cell else None, "client_id": _who(body, request),
            "ts_utc": (body.created_at_client or now_utc().isoformat()), "demo": False}
    try:  # la hora del cliente solo se acepta si es válida y no viene del futuro
        ts = datetime.fromisoformat(item["ts_utc"].replace("Z", "+00:00"))
        if ts.tzinfo is None or ts > now_utc() + timedelta(minutes=5):
            raise ValueError
        item["ts_utc"] = ts.astimezone(timezone.utc).isoformat()
    except Exception:
        item["ts_utc"] = now_utc().isoformat()
    if SERVERLESS:
        # En Vercel el "teléfono" es la cookie del visitante (no se guarda en la memoria del servidor: otra instancia no la vería)
        own = list(_own_ctx.get() or [])
        same = [x for x in own if x["district"] == item["district"] and CommunityStore.fresh(x)]
        if same and all(x["observation"] == item["observation"] for x in same):
            status = "duplicate"
        else:
            status = "replaced" if same else "created"
            own = ([x for x in own if not any(x is y for y in same) and CommunityStore.fresh(x)] + [item])[-12:]
            _own_ctx.set(own)
            response.set_cookie("apv_c", quote(json.dumps(own, ensure_ascii=False, separators=(",", ":"))), max_age=COOKIE_AGE,
                                path="/", samesite="lax", httponly=True)
    else:
        status = store.add(item)
    tally = store.tally(body.district, include_demo())
    what = {"helo": "Registramos que helaron tus cultivos.", "no_helo": "Registramos que no helaron.",
            "dano_hojas": "Registramos hojas quemadas por el frío."}[body.observation]
    msg = {"created": f"Gracias. {what}",
           "replaced": f"Listo: cambiamos tu aviso anterior. {what}",
           "duplicate": "Ya habías avisado lo mismo hoy. Cuenta un solo aviso por teléfono."}[status]
    msg += " Es un aviso de vecino, sin verificar: no cambia el pronóstico."
    return S.ConfirmOut(ok=True, duplicate=status == "duplicate", replaced=status == "replaced", tally=tally, message=msg, voice=msg)


@app.get("/api/community/summary", response_model=S.CommunityOut, tags=["comunidad"])
def community_summary(district: str = "huaraz"):
    if district not in E.DISTRICTS:
        raise HTTPException(404, f"Distrito desconocido: {district}")
    return S.CommunityOut(tally=store.tally(district, include_demo()), recent=store.recent(district, include_demo()),
                          note=((("Incluye avisos de ejemplo de demostración. " if include_demo() else "")
                                 + ("En esta versión de prueba los avisos se guardan solo en tu teléfono; para compartirlos entre agricultores falta conectar una base de datos. "
                                    if SERVERLESS else "Avisos de vecinos de las últimas 24 horas. ") + COMMUNITY_NOTE)))


@app.get("/api/radio/bulletin", response_model=S.BulletinOut, tags=["comunidad"])
def radio_bulletin(district: str = "huaraz", crop: Optional[str] = None):
    b = bundle()
    d, dcrop, i, j, loc = resolve(district, None, b)
    cid = crop_or_400(crop, dcrop)
    n = ref_now()
    h = E.home(b, i, j, cid, n, d["lat"], d["lon"])
    s = E.sowing_advice(b, i, j, cid, n, d["lat"], d["lon"], d["alt"])
    tally = store.tally(district, include_demo())
    bl = E.compose_bulletin(d["name"], h, s, {"total": tally.total, "helo": tally.helo, "demo": tally.demo_included, "shared": not SERVERLESS}, n)
    return S.BulletinOut(district=d["name"], community=tally, source=source_info(), **bl)


def hour_items(b: ForecastBundle, now: datetime) -> tuple[list[S.HourItem], int, Optional[int]]:
    today = E.peru(now).date()
    nights = E.future_nights(b, now, 4)
    pico_dt = None
    if nights:
        d = nights[0].utc_date
        pico_dt = datetime(d.year, d.month, d.day, 9, tzinfo=timezone.utc)
    items, pico_idx = [], None
    for k, t in enumerate(b.times_utc):
        p = E.peru(t)
        is_p = pico_dt is not None and t == pico_dt
        if is_p:
            pico_idx = k
        items.append(S.HourItem(idx=k, utc=t.strftime("%Y-%m-%dT%H:00Z"), utc_label=t.strftime("%H:00 UTC"),
                                peru_label=p.strftime("%H:00"), peru_date=p.date().isoformat(), day_offset=(p.date() - today).days,
                                is_pico=is_p))
    return items, E.nearest_hour_index(b, now), pico_idx


@app.get("/api/grid/compare", response_model=S.GridCompareOut, tags=["jurado"])
def grid_compare(hour: Optional[int] = Query(default=None, ge=0, le=HORIZON_H - 1)):
    b = bundle()
    n = ref_now()
    items, now_idx, pico_idx = hour_items(b, n)
    idx = hour if hour is not None else (pico_idx if pico_idx is not None else now_idx)
    idx = max(0, min(int(idx), len(items) - 1))
    f = E.grid_fields(b, idx)
    return S.GridCompareOut(source=source_info(), hour=items[idx], hours=items, pico_idx=pico_idx, now_idx=now_idx, shape=[70, 35],
                            ia=S.FieldSet(**f["ia"]), gfs=S.FieldSet(**f["gfs"]), gfs_native_shape=f["gfs_native_shape"],
                            stats=f["stats"], resolution_km={"gfs": 27.8, "model": 3.0},
                            layers=["GFS 17x13 (~27 km)", "Modelo 70x35 (3 km)"])


@app.post("/api/predict-live", response_model=S.PredictLiveOut, tags=["jurado"])
def predict_live(body: S.PredictLiveIn):
    prov = cur_provider()
    t0 = time.perf_counter()
    b = prov.forecast(HORIZON_H, force=True)
    t1 = time.perf_counter()
    did = body.district or "huaraz"
    d = E.DISTRICTS.get(did)
    if not d:
        raise HTTPException(404, f"Distrito desconocido: {did}")
    i, j = body.cell if body.cell else b.terrain.anchor_cell(d["lat"], d["lon"], d["alt"])
    n = ref_now()
    h = E.home(b, i, j, d["crop"], n, d["lat"], d["lon"])
    t2 = time.perf_counter()
    stages = b.meta.get("stages") or {"ingest_ms": None, "inference_ms": round((t1 - t0) * 1000, 1),
                                      "postprocess_ms": round((t2 - t1) * 1000, 1)}
    hl = prov.health()
    tn = h["tonight"]
    stored = None
    if hl["kind"] == "precalculado":
        stored = {"issued_peru": hl.get("issued_peru"), "infer_sec": hl.get("infer_sec"), "device": hl.get("device"),
                  "model": hl.get("model"), "checkpoints": hl.get("checkpoints"), "kaggle_score": hl.get("kaggle_score"),
                  "stale": bool(hl.get("stale")), "origin": hl.get("origin")}
        honesty = ("Pronóstico REAL del modelo del equipo, calculado antes en una GPU con el GFS del día. Este botón relee ese "
                   "resultado guardado y recalcula la decisión de campo en vivo; no vuelve a ejecutar las redes en el servidor."
                   + (" El archivo ya no cubre la hora actual: se muestra como la última corrida disponible." if stored["stale"] else ""))
    elif hl["live"]:
        honesty = "Inferencia real con el modelo cargado."
    else:
        honesty = "Resultado de un simulador físico: sirve para probar la app. No es una predicción real."
    return S.PredictLiveOut(
        ok=True, provider=hl["provider"], kind=hl["kind"], live=bool(hl["live"]), source=hl["source"], detail=hl["detail"],
        latency_ms=round((t2 - t0) * 1000, 1), stages=stages, input_shape=[1, 17, 13, 4], output_shape=list(b.ia.shape[1:]),
        n_cells=int(b.ia.shape[1] * b.ia.shape[2]), variables=["RH %", "T K", "U m/s", "V m/s"],
        generated_at_utc=n.strftime("%Y-%m-%dT%H:%M:%SZ"),
        summary={"district": d["name"], "cell": [int(i), int(j)], "tonight_tmin_c": tn["tmin_c"], "frost_type": tn["frost_type"],
                 "level": tn["level_name"], "hours": int(b.hours)},
        honesty=honesty, stored=stored)


@app.get("/api/demo/scenario", response_model=S.ScenarioOut, tags=["jurado"])
def get_scenario():
    p = provider()
    note = ("Pronóstico real del modelo; los demás escenarios son simulaciones para probar la app." if p.kind != "simulado"
            else "Solo simulador: no hay snapshot del modelo cargado.")
    return S.ScenarioOut(scenario=active_scenario() or "real", options=scenario_options(), note=note)


@app.post("/api/demo/scenario", response_model=S.ScenarioOut, tags=["jurado"])
def set_scenario(body: S.ScenarioIn, response: Response):
    p = provider()
    if body.scenario not in scenario_options():
        raise HTTPException(409, "Este servidor no tiene un pronóstico real cargado: solo hay escenarios simulados.")
    if p.kind == "simulado" and not SERVERLESS:
        p.set_scenario(body.scenario)  # en local con simulador también se fija en el proveedor
    # con pronóstico real (o en Vercel) el escenario es solo del visitante: viaja en su cookie
    response.set_cookie("apv_scn", body.scenario, max_age=COOKIE_AGE, path="/", samesite="lax")
    return S.ScenarioOut(scenario=body.scenario, options=scenario_options(),
                         note=("Mostrando el pronóstico real del modelo." if body.scenario == "real" else "Escenario simulado aplicado (solo para ti)."))


# ------------------------------------------------------------------ frontend
if FRONTEND.exists():
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FRONTEND / "index.html")

    app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
