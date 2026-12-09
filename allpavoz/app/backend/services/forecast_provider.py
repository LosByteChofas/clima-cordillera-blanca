"""Proveedores de pronóstico para AllpaVoz 3K.

Contrato (no cambia entre fases):
    BaseForecastProvider.forecast(...) -> ForecastBundle
        ia  : (H, 70, 35, 4)  salida 3 km  [RH %, T K, U m/s, V m/s]
        gfs : (H, 17, 13, 4)  entrada ~27 km (misma convención)
        gfs_on_wrf : gfs repetido sobre la grilla 70x35 (vecino más cercano), para comparar

Fase 1: MockAndeanProvider (físicamente plausible, sobre el DEM oficial de static.npz).
Fase 2: se agrega OpenMeteoV15Provider(BaseForecastProvider) y se elige con la variable de
entorno ALLPAVOZ_PROVIDER=snapshot  (ver get_provider()). El motor agronómico y el frontend no cambian.

Convenciones: tiempos en UTC; filas WRF 0 = sur, columnas 0 = oeste (como static.npz).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
GFS_LATS = np.linspace(-11.25, -7.25, 17).astype(np.float64)
GFS_LONS = np.linspace(-79.0, -76.0, 13).astype(np.float64)
SCENARIOS = ("normal", "helada_blanca", "helada_negra")


# --------------------------------------------------------------------------- terreno
class Terrain:
    """DEM oficial (static.npz) y derivadas (pendiente, aspecto, curvatura, TPI 3/7/15)."""

    def __init__(self, path: Path | None = None):
        z = np.load(path or (DATA_DIR / "terreno_70x35.npz"))
        self.dem = z["dem"].astype(np.float64)
        self.lats = z["lats"].astype(np.float64)
        self.lons = z["lons"].astype(np.float64)
        self.slope = z["slope"].astype(np.float64)
        self.aspect = z["aspect"].astype(np.float64)
        self.curv = z["curv"].astype(np.float64)
        self.tpi3 = z["tpi3"].astype(np.float64)
        self.tpi7 = z["tpi7"].astype(np.float64)
        self.tpi15 = z["tpi15"].astype(np.float64)
        # celda GFS que cubre cada celda WRF (vecino más cercano)
        self.gi = np.abs(self.lats[:, None] - GFS_LATS[None, :]).argmin(1)  # (70,)
        self.gj = np.abs(self.lons[:, None] - GFS_LONS[None, :]).argmin(1)  # (35,)

    def nearest_cell(self, lat: float, lon: float) -> tuple[int, int]:
        return int(np.abs(self.lats - lat).argmin()), int(np.abs(self.lons - lon).argmin())

    def anchor_cell(self, lat: float, lon: float, town_alt_m: float, radius: int = 2) -> tuple[int, int]:
        """Celda de la grilla de 3 km más parecida al pueblo: cercana y con altitud parecida.

        El DEM de 3 km promedia relieve; en pueblos de valle la celda más cercana puede caer en un cerro.
        """
        i0, j0 = self.nearest_cell(lat, lon)
        best, best_s = (i0, j0), 1e18
        for i in range(max(0, i0 - radius), min(70, i0 + radius + 1)):
            for j in range(max(0, j0 - radius), min(35, j0 + radius + 1)):
                s = abs(self.dem[i, j] - town_alt_m) + 120.0 * math.hypot(i - i0, j - j0)
                if s < best_s:
                    best, best_s = (i, j), s
        return best


# --------------------------------------------------------------------------- estructuras
@dataclass
class ForecastBundle:
    times_utc: list[datetime]
    ia: np.ndarray
    gfs: np.ndarray
    gfs_on_wrf: np.ndarray
    terrain: Terrain
    meta: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def hours(self) -> int:
        return len(self.times_utc)

    def t_c(self, which: str = "ia") -> np.ndarray:
        arr = self.ia if which == "ia" else self.gfs_on_wrf
        return arr[..., 1] - 273.15

    def wind_ms(self, which: str = "ia") -> np.ndarray:
        arr = self.ia if which == "ia" else self.gfs_on_wrf
        return np.hypot(arr[..., 2], arr[..., 3])

    def rh(self, which: str = "ia") -> np.ndarray:
        return (self.ia if which == "ia" else self.gfs_on_wrf)[..., 0]


class BaseForecastProvider(ABC):
    name: str = "base"
    kind: str = "abstracto"

    @abstractmethod
    def forecast(self, hours: int = 96, start_utc: Optional[datetime] = None,
                 scenario: Optional[str] = None, force: bool = False) -> ForecastBundle:
        """Devuelve el pronóstico horario desde start_utc (por defecto: ahora - 12 h)."""

    @abstractmethod
    def health(self) -> dict:
        """Estado del proveedor para /api/health (nunca ocultar errores)."""

    def reference_now(self) -> datetime:
        """Instante respecto al cual se habla de 'hoy', 'esta noche'. Por defecto, el reloj real."""
        return datetime.now(timezone.utc)

    def set_scenario(self, scenario: str) -> None:  # solo el simulador lo usa
        raise NotImplementedError("Este proveedor no tiene escenarios de demostración.")

    @property
    def scenario(self) -> Optional[str]:
        return None


# --------------------------------------------------------------------------- física simulada
def es_kpa(t_c):
    """Presión de vapor de saturación (Magnus), kPa."""
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def dewpoint_c(t_c, rh):
    e = np.maximum(rh, 1.0) / 100.0 * es_kpa(t_c)
    a = np.log(e / 0.6108)
    return 237.3 * a / (17.27 - a)


def _smooth(v: float, a: float, b: float) -> float:
    x = min(max((v - a) / (b - a), 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _diurnal(h_local: np.ndarray) -> np.ndarray:
    """Curva diurna normalizada (máx ~14:00, mín ~05:30), noches largas y planas."""
    f = np.cos(2 * np.pi * (h_local - 14.0) / 24.0) + 0.20 * np.cos(4 * np.pi * (h_local - 12.0) / 24.0)
    return f / 1.2


def _night_weight(h_local: np.ndarray) -> np.ndarray:
    """0 de día, 1 de madrugada (enfriamiento radiativo): sube de 18 a 22 h y baja de 05 a 08 h (hora de Perú)."""
    h = np.asarray(h_local, dtype=np.float64) % 24
    evening = np.clip((h - 18.0) / 4.0, 0.0, 1.0)            # 18-22 h -> 0..1
    morning = np.clip((8.0 - h) / 3.0, 0.0, 1.0)             # 05-08 h -> 1..0
    return np.where(h >= 12.0, evening, morning)


class MockAndeanProvider(BaseForecastProvider):
    """Simulador físicamente plausible (Fase 1). No es el modelo: sirve para construir y probar la app.

    Reproduce: gradiente térmico con la altitud, ciclo diurno, enfriamiento nocturno extra
    en hondonadas planas (aire frío que se acumula), brisa de valle a lo largo del Callejón de Huaylas
    (eje NNO-SSE), viento sinóptico del este que crece con la altura, y un humedad que depende del
    punto de rocío (no de la temperatura), de modo que la helada blanca/negra surge de la física.
    El "GFS de 27 km" es el promedio por bloque del campo real sin la microescala.
    """

    name = "mock-andean"
    kind = "simulado"

    def __init__(self, scenario: Optional[str] = None):
        self.terrain = Terrain()
        self._scenario = scenario or os.getenv("ALLPAVOZ_SCENARIO", "helada_negra")
        if self._scenario not in SCENARIOS:
            self._scenario = "helada_negra"
        self._lock = threading.Lock()
        self._cache: dict[tuple, ForecastBundle] = {}

    # -- escenarios de demostración (solo Vista Jurado)
    @property
    def scenario(self) -> str:
        return self._scenario

    def set_scenario(self, scenario: str) -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"Escenario no válido: {scenario}. Opciones: {', '.join(SCENARIOS)}")
        with self._lock:
            self._scenario = scenario
            self._cache.clear()

    def health(self) -> dict:
        return {
            "provider": self.name,
            "kind": self.kind,
            "ok": True,
            "live": False,
            "source": "Datos simulados (Fase 1)",
            "detail": "Simulador físico sobre el DEM oficial. Se reemplaza por Open-Meteo GFS + modelo v5_v3 en la Fase 2.",
            "scenario": self._scenario,
        }

    # -- generación
    def forecast(self, hours: int = 96, start_utc: Optional[datetime] = None,
                 scenario: Optional[str] = None, force: bool = False) -> ForecastBundle:
        scenario = scenario or self._scenario
        if start_utc is None:
            now = datetime.now(timezone.utc)
            start_utc = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=12)
        start_utc = start_utc.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
        key = (start_utc, hours, scenario)
        with self._lock:
            if not force and key in self._cache:
                return self._cache[key]
        t0 = time.perf_counter()
        bundle = self._generate(start_utc, hours, scenario)
        bundle.meta["generation_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        with self._lock:
            if len(self._cache) > 6:
                self._cache.clear()
            self._cache[key] = bundle
        return bundle

    def _generate(self, start_utc: datetime, hours: int, scenario: str) -> ForecastBundle:
        T = self.terrain
        times = [start_utc + timedelta(hours=k) for k in range(hours)]
        seed = int(hashlib.sha256(start_utc.strftime("%Y%m%d").encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        H = hours
        h_local = np.array([(t.hour - 5) % 24 for t in times], dtype=np.float64)          # (H,)
        # día local de cada hora (para que la anomalía sinóptica cambie noche a noche)
        day_idx = np.array([((t - timedelta(hours=5) - timedelta(hours=18)).date() - (times[0] - timedelta(hours=23)).date()).days
                            for t in times])
        day_idx = np.clip(day_idx, 0, None)

        z = T.dem[None, :, :]                       # (1,70,35)
        zk = (z - 3000.0) / 1000.0
        f = _diurnal(h_local)[:, None, None]
        nw = _night_weight(h_local)[:, None, None]

        # --- anomalía sinóptica por noche (se atenúa en los días siguientes: sirve para "cuándo sembrar")
        if scenario == "normal":
            night_anom = np.array([-0.5, -0.2, -0.8, 0.0, -0.4, 0.0])
            td0_base = 3.0
        elif scenario == "helada_negra":
            night_anom = np.array([-6.0, -4.2, -2.2, -0.8, -0.4, -1.0])
            td0_base = -14.0
        else:  # helada_blanca
            night_anom = np.array([-5.0, -3.4, -1.6, -0.6, 0.0, -0.8])
            td0_base = 4.5
        anom_h = night_anom[np.clip(day_idx, 0, len(night_anom) - 1)][:, None, None]

        # --- ruido suave en espacio y tiempo (determinista por día)
        noise = self._smooth_noise(rng, H)

        # --- temperatura (K) sin microescala (lo que "ve" un modelo grueso) y con microescala
        base = 285.0 - 6.2 * zk                  # 285 K (11.85 °C) a 3000 m, gradiente 6.2 K/km
        amp = 6.5
        t_smooth = base + amp * f + anom_h * (0.15 + 0.85 * nw) + 0.35 * noise
        pool = np.clip(-T.tpi3 / 220.0, 0, 1) * (1.0 - np.clip((T.slope - 4.0) / 12.0, 0, 0.6))
        t_micro = t_smooth - 4.5 * pool[None] * nw * (0.55 + 0.45 * np.clip(-anom_h / 5.0, 0, 1))

        # --- humedad: punto de rocío (se conserva), RH sale de T y Td
        td = td0_base - 2.0 * zk + 0.9 * np.cos(2 * np.pi * (h_local[:, None, None] - 15.0) / 24.0) + 0.4 * noise
        if scenario == "helada_negra":
            td = td - 1.5 * nw
        td_cap = lambda tc, tdv: np.minimum(tdv, tc - 0.25)   # no sobresaturar
        rh_of = lambda tc, tdv: np.clip(100.0 * es_kpa(td_cap(tc, tdv)) / es_kpa(tc), 4.0, 100.0)
        tc_m, tc_s = t_micro - 273.15, t_smooth - 273.15
        rh_micro = rh_of(tc_m, td)
        rh_smooth = rh_of(tc_s, td)

        # --- viento
        hh = h_local[:, None, None]
        syn_scale = 3.0 + 3.2 * np.clip((z - 3000.0) / 2500.0, 0, 1.5)
        mix = 0.6 + 0.4 * np.cos(2 * np.pi * (hh - 14.5) / 24.0)
        u_syn = -syn_scale * mix * 0.9
        v_syn = 0.25 * syn_scale * mix * np.sin(2 * np.pi * (hh - 9.0) / 24.0)
        vmask = np.clip(-T.tpi15 / 450.0, 0, 1)[None]
        vg = np.cos(2 * np.pi * (hh - 15.0) / 24.0)                # + = valle arriba (de día)
        vg = np.where(vg < 0, 0.7 * vg, vg)
        vamp = 2.6 * vmask * vg
        th = np.deg2rad(150.0)                                    # rumbo de la brisa valle-arriba (hacia el SSE)
        u_val, v_val = vamp * np.sin(th), vamp * np.cos(th)
        calm = 1.0 - 0.55 * pool[None] * nw
        u_s, v_s = (u_syn + u_val), (v_syn + v_val)
        u_micro = u_s * calm + 0.35 * noise
        v_micro = v_s * calm + 0.30 * np.roll(noise, 7, axis=1)

        ia = np.stack([rh_micro, t_micro, u_micro, v_micro], axis=-1).astype(np.float32)

        # --- "GFS 27 km": promedio por bloque del campo SIN microescala
        coarse_src = np.stack([rh_smooth, t_smooth, u_s, v_s], axis=-1)
        gfs = self._block_mean(coarse_src)
        gfs_on = gfs[:, T.gi][:, :, T.gj, :]
        meta = {"provider": self.name, "kind": self.kind, "scenario": scenario, "hours": H,
                "start_utc": times[0].isoformat(), "end_utc": times[-1].isoformat()}
        return ForecastBundle(times, ia, gfs.astype(np.float32), gfs_on.astype(np.float32), T, meta)

    def _smooth_noise(self, rng: np.random.Generator, H: int) -> np.ndarray:
        """Campo aleatorio suave (espacio) con correlación temporal AR(1). Amplitud ~1."""
        coarse = rng.standard_normal((H, 8, 5))
        for k in range(1, H):
            coarse[k] = 0.92 * coarse[k - 1] + 0.39 * coarse[k]
        yi = np.linspace(0, 7, 70)
        xi = np.linspace(0, 4, 35)
        i0 = np.clip(np.floor(yi).astype(int), 0, 6); fy = (yi - i0)[None, :, None]
        j0 = np.clip(np.floor(xi).astype(int), 0, 3); fx = (xi - j0)[None, None, :]
        a = coarse[:, i0][:, :, j0]; b = coarse[:, i0][:, :, j0 + 1]
        c = coarse[:, i0 + 1][:, :, j0]; d = coarse[:, i0 + 1][:, :, j0 + 1]
        out = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
        return out

    def _block_mean(self, arr: np.ndarray) -> np.ndarray:
        """(H,70,35,4) -> (H,17,13,4) promediando las celdas WRF que caen en cada celda GFS."""
        T = self.terrain
        H = arr.shape[0]
        out = np.zeros((H, 17, 13, 4))
        cnt = np.zeros((17, 13))
        for i in range(70):
            for j in range(35):
                out[:, T.gi[i], T.gj[j], :] += arr[:, i, j, :]
                cnt[T.gi[i], T.gj[j]] += 1
        m = cnt > 0
        out[:, m, :] /= cnt[m][None, :, None]
        # celdas GFS fuera del dominio WRF: se rellenan con el vecino cubierto más cercano
        cov = np.argwhere(m)
        for i in range(17):
            for j in range(13):
                if not m[i, j]:
                    d = np.abs(cov[:, 0] - i) + np.abs(cov[:, 1] - j)
                    ii, jj = cov[d.argmin()]
                    out[:, i, j, :] = out[:, ii, jj, :]
        return out



# --------------------------------------------------------------------------- pronóstico real precalculado
class SnapshotProvider(BaseForecastProvider):
    """Pronóstico REAL ya calculado por el modelo del equipo (ensamble v5_v3, 54 checkpoints).

    Lee el snapshot.json que genera app/export_snapshot.py (modelo + GFS de Open-Meteo, 48 h, 70x35).
    El snapshot trae temperatura, humedad y RAPIDEZ del viento (sin dirección): U = rapidez, V = 0.
    Si el snapshot ya no cubre la hora actual, la app habla "como de" la hora en que se emitió y lo dice.
    """

    kind = "precalculado"

    def __init__(self, path: Optional[Path] = None, data: Optional[dict] = None, origin: str = "incluido en la app"):
        if data is None:
            path = Path(path or os.getenv("ALLPAVOZ_SNAPSHOT") or (DATA_DIR / "snapshot.json"))
            data = json.loads(path.read_text(encoding="utf-8"))
        d = data
        self.origin = origin
        m = d["meta"]
        H, R, C = (int(x) for x in d["shape"])
        if (R, C) != (70, 35):
            raise ValueError(f"El snapshot debe ser 70x35, no {R}x{C}.")
        self.snap_meta = m
        self.model_short = str(m.get("model", "modelo")).split("_kaggle")[0]  # v5_v3_kaggle_0.51879 -> v5_v3
        self.device_short = str(m.get("device", "GPU")).split()[0]          # "cuda (snapshot v5_v3)" -> cuda
        self.name = f"snapshot-{self.model_short}"
        self.times = [datetime.strptime(str(t), "%Y%m%d%H").replace(tzinfo=timezone.utc) for t in d["times_utc"]]
        if len(self.times) != H:
            raise ValueError("El snapshot tiene un número de horas distinto al declarado.")
        iss = self._issued(m.get("computed_at"), self.times[0])
        # la hora de emisión debe caer dentro de los datos; si el archivo trae una fecha incoherente, se usa la primera hora
        self.issued_utc = iss if self.times[0] - timedelta(hours=3) <= iss <= self.times[-1] else self.times[0]
        have = set(self.times)
        if not any(t.hour == 6 and (t + timedelta(hours=5)) in have for t in self.times):
            raise ValueError("El pronóstico no incluye ninguna madrugada completa (01 a 06 h de Perú).")
        T = Terrain()
        if not (np.allclose(T.lats, d["lats"], atol=2e-3) and np.allclose(T.lons, d["lons"], atol=2e-3)):
            raise ValueError("La grilla del snapshot no coincide con el terreno de la app.")

        self._sanity(d, H, R, C)

        def pack(prefix: str) -> np.ndarray:
            rh = np.clip(np.asarray(d[f"{prefix}_rh"], dtype=np.float64).reshape(H, R, C), 0.0, 100.0)
            tk = np.asarray(d[f"{prefix}_tc10"], dtype=np.float64).reshape(H, R, C) / 10.0 + 273.15
            ws = np.asarray(d[f"{prefix}_ws10"], dtype=np.float64).reshape(H, R, C) / 10.0
            return np.stack([rh, tk, ws, np.zeros_like(ws)], axis=-1)

        ia, gon = pack("ia"), pack("gfs")
        gfs = self._block_mean(T, gon)
        meta = {"provider": self.name, "kind": self.kind, "hours": H, "start_utc": self.times[0].isoformat(),
                "end_utc": self.times[-1].isoformat(), "issued_utc": self.issued_utc.isoformat(),
                "model": self.model_short, "checkpoints": m.get("checkpoints"), "kaggle_score": m.get("kaggle_score"),
                "infer_sec": m.get("infer_sec"), "device": self.device_short}
        self._bundle = ForecastBundle(self.times, ia.astype(np.float32), gfs.astype(np.float32), gon.astype(np.float32), T, meta)

    @staticmethod
    def _sanity(d: dict, H: int, R: int, C: int) -> None:
        """Rechaza archivos corruptos: tamaños que no cuadran o valores imposibles (no se muestran datos absurdos)."""
        n = H * R * C
        for k in ("ia_tc10", "ia_rh", "ia_ws10", "gfs_tc10", "gfs_rh", "gfs_ws10"):
            if len(d[k]) != n:
                raise ValueError(f"El campo {k} no tiene {n} valores.")
        t = np.asarray(d["ia_tc10"], dtype=np.float64) / 10.0
        w = np.asarray(d["ia_ws10"], dtype=np.float64) / 10.0
        if not (np.isfinite(t).all() and -45.0 <= t.min() and t.max() <= 45.0):
            raise ValueError("Temperaturas fuera de rango (-45 a 45 °C).")
        if not (np.isfinite(w).all() and w.min() >= 0.0 and w.max() <= 70.0):
            raise ValueError("Viento fuera de rango (0 a 70 m/s).")

    @staticmethod
    def _issued(text: Optional[str], fallback: datetime) -> datetime:
        try:  # "2026-11-29 18:52 Lima" -> UTC (Lima = UTC-5)
            return datetime.strptime(str(text)[:16], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc) + timedelta(hours=5)
        except Exception:
            return fallback

    @staticmethod
    def _block_mean(T: Terrain, arr: np.ndarray) -> np.ndarray:
        """(H,70,35,4) -> (H,17,13,4): promedio de las celdas de 3 km que caen en cada celda de 27 km."""
        H = arr.shape[0]
        out = np.zeros((H, 17, 13, 4))
        cnt = np.zeros((17, 13))
        for i in range(70):
            for j in range(35):
                out[:, T.gi[i], T.gj[j], :] += arr[:, i, j, :]
                cnt[T.gi[i], T.gj[j]] += 1
        m = cnt > 0
        out[:, m, :] /= cnt[m][None, :, None]
        cov = np.argwhere(m)
        for i in range(17):
            for j in range(13):
                if not m[i, j]:
                    dd = np.abs(cov[:, 0] - i) + np.abs(cov[:, 1] - j)
                    ii, jj = cov[dd.argmin()]
                    out[:, i, j, :] = out[:, ii, jj, :]
        return out

    def _covers(self, real: datetime) -> bool:
        return self.issued_utc - timedelta(hours=1) <= real <= self.times[-1]

    @property
    def stale(self) -> bool:
        return not self._covers(datetime.now(timezone.utc))

    def reference_now(self) -> datetime:
        real = datetime.now(timezone.utc)
        return real if self._covers(real) else self.issued_utc

    def forecast(self, hours: int = 96, start_utc: Optional[datetime] = None,
                 scenario: Optional[str] = None, force: bool = False) -> ForecastBundle:
        return self._bundle

    def health(self) -> dict:
        m = self.snap_meta
        ip = (self.issued_utc - timedelta(hours=5)).strftime("%Y-%m-%d %H:%M")
        stale = self.stale
        return {
            "provider": self.name, "kind": self.kind, "ok": True, "live": False, "stale": stale,
            "source": f"Modelo {self.model_short} · {m.get('checkpoints')} redes (precalculado)",
            "detail": (f"Pronóstico real del modelo {self.model_short} ({m.get('checkpoints')} checkpoints, puntaje Kaggle "
                       f"{m.get('kaggle_score')}), calculado el {ip} (hora de Perú) con el GFS de Open-Meteo. "
                       + ("Ya no cubre la hora actual: se muestra como archivo." if stale else "Cubre la hora actual.")
                       + (" Datos tomados del repositorio del equipo, sin volver a desplegar la app." if str(self.origin).startswith("remoto") else "")),
            "issued_peru": ip, "model": self.model_short, "checkpoints": m.get("checkpoints"),
            "kaggle_score": m.get("kaggle_score"), "infer_sec": m.get("infer_sec"), "device": self.device_short,
            "horizon_hours": len(self.times), "scenario": None, "origin": self.origin,
        }


# --------------------------------------------------------------------------- pronóstico más reciente, sin redeplegar
# Quien corra el motor (python app/export_snapshot.py) sube el snapshot.json nuevo a GitHub y la app lo toma sola:
# cada ALLPAVOZ_SNAPSHOT_TTL segundos (600 por defecto) mira las direcciones configuradas y usa el archivo MÁS NUEVO
# que sea válido. Si algo falla (sin red, 404, archivo dañado, más viejo que el incluido) sigue con el que ya tiene.
REMOTE_TTL_S = float(os.getenv("ALLPAVOZ_SNAPSHOT_TTL", "600"))
REMOTE_TIMEOUT_S = float(os.getenv("ALLPAVOZ_SNAPSHOT_TIMEOUT", "2.5"))
REMOTE_MAX_BYTES = 12 * 1024 * 1024
DEFAULT_REMOTE_URLS = (
    "https://raw.githubusercontent.com/LosByteChofas/clima-cordillera-blanca/datos-pronostico/snapshot.json",
    "https://raw.githubusercontent.com/LosByteChofas/clima-cordillera-blanca/main/app/static/snapshot.json",
    "https://raw.githubusercontent.com/LosByteChofas/clima-cordillera-blanca/feat/modelo-v5/app/static/snapshot.json",
)


def remote_urls() -> list[str]:
    """ALLPAVOZ_SNAPSHOT_URL (varias separadas por coma; 'off' la apaga). Sin configurar: activa solo en Vercel."""
    v = os.getenv("ALLPAVOZ_SNAPSHOT_URL")
    if v is not None:
        return [] if v.strip().lower() in ("", "off", "0", "no") else [u.strip() for u in v.split(",") if u.strip()]
    return list(DEFAULT_REMOTE_URLS) if (os.getenv("VERCEL") or os.getenv("ALLPAVOZ_SERVERLESS")) else []


class _Remote:
    lock = threading.Lock()
    checked: Optional[float] = None
    provider: Optional["SnapshotProvider"] = None
    status = "sin consultar"
    in_use = False


def _fetch(url: str) -> tuple[str, str, Optional[bytes]]:
    req = urllib.request.Request(url, headers={"User-Agent": "AllpaVoz3K", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=REMOTE_TIMEOUT_S) as r:
            if int(r.headers.get("Content-Length") or 0) > REMOTE_MAX_BYTES:
                return url, "archivo demasiado grande", None
            raw = r.read(REMOTE_MAX_BYTES + 1)
            if len(raw) > REMOTE_MAX_BYTES:
                return url, "archivo demasiado grande", None
            return url, "ok", raw
    except urllib.error.HTTPError as e:
        return url, f"HTTP {e.code}", None
    except Exception as e:  # sin red, tiempo agotado, certificado...
        return url, type(e).__name__, None


def refresh_remote(force: bool = False) -> Optional["SnapshotProvider"]:
    urls = remote_urls()
    if not urls:
        return None
    now = time.monotonic()
    if _Remote.checked is not None and not force and now - _Remote.checked < REMOTE_TTL_S:
        return _Remote.provider
    if not _Remote.lock.acquire(blocking=False):      # otro hilo ya está consultando: mientras tanto se usa lo que hay
        return _Remote.provider
    try:
        _Remote.checked = now
        with ThreadPoolExecutor(max_workers=len(urls)) as ex:
            futs = [ex.submit(_fetch, u) for u in urls]
            wait(futs, timeout=REMOTE_TIMEOUT_S + 1.0)
            results = [f.result() for f in futs if f.done()]
        best, notes = None, []
        for url, st, raw in results:
            tail = url.split("//", 1)[-1].replace("raw.githubusercontent.com/", "")      # repositorio/rama/archivo
            if raw is None:
                notes.append(f"{tail}: {st}")
                continue
            try:
                prov = SnapshotProvider(data=json.loads(raw.decode("utf-8")), origin=f"remoto ({tail})")
            except Exception as e:
                notes.append(f"{tail}: archivo no válido ({type(e).__name__})")
                continue
            if best is None or prov.issued_utc > best.issued_utc:
                best = prov
        keep = _Remote.provider
        if best is not None and (keep is None or best.issued_utc >= keep.issued_utc):
            _Remote.provider = best
            _Remote.status = "ok: " + best.origin + ", emitido " + (best.issued_utc - timedelta(hours=5)).strftime("%Y-%m-%d %H:%M")
        else:
            _Remote.status = ("sin cambios" if keep else "sin archivo remoto utilizable") + (" · " + "; ".join(notes) if notes else "")
    except Exception as e:  # nunca romper la app por la actualización
        _Remote.status = f"error: {type(e).__name__}"
    finally:
        _Remote.lock.release()
    return _Remote.provider


def remote_status() -> dict:
    return {"urls": remote_urls(), "status": _Remote.status, "ttl_s": REMOTE_TTL_S, "in_use": _Remote.in_use}


# --------------------------------------------------------------------------- selector
_PROVIDER: Optional[BaseForecastProvider] = None


_MOCK: Optional[MockAndeanProvider] = None


def get_mock_provider() -> MockAndeanProvider:
    global _MOCK
    if _MOCK is None:
        _MOCK = MockAndeanProvider()
    return _MOCK


def snapshot_available() -> bool:
    return Path(os.getenv("ALLPAVOZ_SNAPSHOT") or (DATA_DIR / "snapshot.json")).exists()


def get_provider() -> BaseForecastProvider:
    """ALLPAVOZ_PROVIDER: auto (por defecto: snapshot real si existe, si no simulador), snapshot o mock."""
    global _PROVIDER
    if _PROVIDER is None:
        which = os.getenv("ALLPAVOZ_PROVIDER", "auto").lower()
        if which == "mock":
            _PROVIDER = get_mock_provider()
        elif which in ("auto", "snapshot"):
            if snapshot_available():
                _PROVIDER = SnapshotProvider()
            elif which == "snapshot":
                raise RuntimeError("ALLPAVOZ_PROVIDER=snapshot pero no existe snapshot.json en app/backend/data/.")
            else:
                _PROVIDER = get_mock_provider()
        else:
            raise RuntimeError("ALLPAVOZ_PROVIDER=%r no es válido (usa auto, snapshot o mock)." % which)
    base = _PROVIDER
    if isinstance(base, SnapshotProvider):
        r = refresh_remote()
        _Remote.in_use = r is not None and r.issued_utc > base.issued_utc
        if _Remote.in_use:
            return r
    return base
