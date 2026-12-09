"""Motor agronómico de AllpaVoz 3K (capa 2).

Convierte el campo meteorológico (RH, T, U, V a 3 km) en decisiones de campo:
  1. Helada negra vs blanca y alerta preventiva desde la tarde anterior.
  2. Cuándo sembrar / no sembrar por cultivo ("Sacos de Semilla" protegidos vs en riesgo).
  3. Dónde sembrar / no sembrar y Plan B (relieve: altitud, pendiente, TPI).
  4. Ventanas de fumigación y riego (viento, VPD).
  5. Boletín de radio (castellano y quechua ancashino) y confirmación comunitaria.

Todo es independiente del proveedor: recibe un ForecastBundle.
Umbrales y reglas están en constantes visibles para que el jurado/técnicos puedan auditarlas.
Horas del modelo en UTC; toda salida para el agricultor en hora de Perú (UTC-5, sin horario de verano).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import numpy as np

from .forecast_provider import ForecastBundle, dewpoint_c, es_kpa

PERU_OFFSET = timedelta(hours=-5)
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "setiembre", "octubre", "noviembre", "diciembre"]
MINUS = "−"

# ----------------------------------------------------------------------------- reglas (auditables)
NIGHT_UTC_HOURS = (6, 7, 8, 9, 10, 11)           # 01:00-06:00 hora de Perú
FROST_C = 0.0                                    # helada
PRECAUTION_C = 2.0                               # precaución
BLACK_FROST_DEPRESSION_C = 3.0                   # T - punto de rocío en la hora más fría: >= 3 °C (aire seco) => helada negra
FUMIGATION_MAX_KMH = 15.0                        # >15 km/h no se fumiga (deriva)
FUMIGATION_IDEAL_KMH = 8.0
POST_FROST_HOUR = 10            # tras una helada no se fumiga antes de las 10:00 (hora de Perú)
SOWING_LOOKAHEAD_NIGHTS = 3                      # noches usadas para clasificar el riesgo de cada celda
AREA_RADIUS_CELLS = 4                            # ~12 km (celda ~3 km) para "Sacos de Semilla"
COLD_POOL_TPI3_M = -100.0                        # TPI(3) por debajo => hondonada
COLD_POOL_MAX_SLOPE = 8.0                        # y pendiente suave
MIN_COMMUNITY_REPORTS = 3                         # avisos mínimos para mencionarlos en el boletín de radio
NEAR_ZONES_KM = 18                               # zonas sugeridas en el mapa: hasta 18 km del cuadro elegido

LEVELS = [
    {"sev": 0, "id": "seguro", "name": "Sin helada"},
    {"sev": 1, "id": "precaucion", "name": "Precaución"},
    {"sev": 2, "id": "leve", "name": "Helada leve"},
    {"sev": 3, "id": "moderada", "name": "Helada moderada"},
    {"sev": 4, "id": "fuerte", "name": "Helada fuerte"},
]

CROPS = {
    "papa_nativa": dict(
        name="Papa nativa", short="Papa", crit_c=-2.0, margin_c=2.0, alt=(2800, 4200), months=[9, 10, 11, 12, 1],
        stage="brotes y hojas tiernas", cover="paja de ichu o costalillos sobre los surcos jóvenes",
        qu="papa"),
    "maiz_amilaceo": dict(
        name="Maíz amiláceo", short="Maíz", crit_c=-2.0, margin_c=2.0, alt=(2200, 3400), months=[9, 10, 11, 12],
        stage="plántulas y hojas", cover="paja o costalillos sobre las plántulas",
        qu="sara"),
    "quinua": dict(
        name="Quinua", short="Quinua", crit_c=-3.0, margin_c=2.0, alt=(2500, 3800), months=[9, 10, 11, 12],
        stage="plántulas (la floración es más delicada)", cover="paja suelta entre surcos",
        qu="kinwa"),
    "palta": dict(
        name="Palta (zona baja)", short="Palta", crit_c=-1.0, margin_c=2.0, alt=(1800, 2600), months=[11, 12, 1, 2, 3],
        stage="plantones y flor", cover="costales o malla sobre los plantones, sin tocar las hojas",
        qu="palta"),
}

DISTRICTS = {
    "huaraz": dict(name="Huaraz", lat=-9.5278, lon=-77.5278, alt=3052, crop="papa_nativa"),
    "carhuaz": dict(name="Carhuaz", lat=-9.2833, lon=-77.6500, alt=2638, crop="maiz_amilaceo"),
    "yungay": dict(name="Yungay", lat=-9.1378, lon=-77.7439, alt=2458, crop="maiz_amilaceo"),
    "caraz": dict(name="Caraz", lat=-9.0472, lon=-77.8133, alt=2256, crop="palta"),
    "recuay": dict(name="Recuay", lat=-9.7222, lon=-77.4586, alt=3394, crop="papa_nativa"),
    "catac": dict(name="Cátac", lat=-9.8097, lon=-77.3000, alt=3600, crop="papa_nativa"),
}

# Lugares de referencia solo para nombrar zonas ("al noreste de Carhuaz"). Posiciones aproximadas.
REFERENCE_PLACES = [
    ("Huaraz", -9.5278, -77.5278), ("Carhuaz", -9.2833, -77.6500), ("Yungay", -9.1378, -77.7439),
    ("Caraz", -9.0472, -77.8133), ("Recuay", -9.7222, -77.4586), ("Cátac", -9.8097, -77.3000),
    ("Marcará", -9.3333, -77.6000), ("Mancos", -9.1667, -77.7167), ("Olleros", -9.6667, -77.4833),
    ("Jangas", -9.4000, -77.5833),
]


# ----------------------------------------------------------------------------- utilidades de tiempo/texto
def is_stale_ref(now_utc: datetime) -> bool:
    """True si el instante de referencia es de un pronóstico archivado (lejos del reloj real)."""
    return abs((datetime.now(timezone.utc) - now_utc).total_seconds()) > 12 * 3600


def peru(dt_utc: datetime) -> datetime:
    return (dt_utc.astimezone(timezone.utc) + PERU_OFFSET).replace(tzinfo=None)


def hhmm(dt_peru: datetime) -> str:
    return f"{dt_peru.hour:02d}:{dt_peru.minute:02d}"


def fmt_t(x: float, d: int = 1) -> str:
    s = f"{abs(x):.{d}f}".replace(".", ",")
    return (MINUS if x < 0 and float(s.replace(",", ".")) != 0 else "") + s


def say_t(x: float) -> str:
    """Temperatura para voz, con el mismo número que se ve en pantalla: 'menos 1,5 grados'."""
    r = round(x, 1)
    s = (f"{abs(r):.1f}").replace(".", ",").replace(",0", "")
    unit = "grado" if abs(r) == 1 else "grados"
    return (f"menos {s} {unit}" if r < 0 else f"{s} {unit}")


def say_hour(h: int) -> str:
    n12 = h % 12 or 12
    tail = "de la madrugada" if h < 5 else "de la mañana" if h < 12 else "de la tarde" if h < 19 else "de la noche"
    if h == 12:
        return "las 12 del día"
    art = "la" if n12 == 1 else "las"
    return f"{art} {n12} {tail}"


def bearing_name(deg: float) -> str:
    names = ["norte", "noreste", "este", "sureste", "sur", "suroeste", "oeste", "noroeste"]
    return names[int(((deg % 360) + 22.5) // 45) % 8]


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


# ----------------------------------------------------------------------------- clasificación
def classify_frost(tmin: float, td_min: float) -> dict:
    if tmin > PRECAUTION_C:
        sev = 0
    elif tmin > FROST_C:
        sev = 1
    elif tmin > -2.0:
        sev = 2
    elif tmin > -4.0:
        sev = 3
    else:
        sev = 4
    kind = "ninguna"
    if sev >= 1:
        kind = "negra" if (tmin - td_min) >= BLACK_FROST_DEPRESSION_C else "blanca"
    return {"sev": sev, "level_id": LEVELS[sev]["id"], "level_name": LEVELS[sev]["name"], "frost_type": kind,
            "is_frost": sev >= 2}


def crop_state(tmin: float, crop: dict) -> str:
    if tmin <= crop["crit_c"]:
        return "riesgo"
    if tmin < crop["crit_c"] + crop["margin_c"]:
        return "cuidado"
    return "protegido"


@dataclass
class Night:
    k: int
    utc_date: date
    idx: list
    evening_peru: date
    window_start_utc: datetime
    window_end_utc: datetime
    tmin: np.ndarray
    hmin: np.ndarray
    td_min: np.ndarray
    rh_min: np.ndarray
    h_lt0: np.ndarray
    h_lt2: np.ndarray


def _nights(bundle: ForecastBundle) -> list[Night]:
    if "nights" in bundle._cache:
        return bundle._cache["nights"]
    T = bundle.t_c()
    RH = bundle.rh()
    out: list[Night] = []
    by_date: dict[date, dict[int, int]] = {}
    for k, t in enumerate(bundle.times_utc):
        by_date.setdefault(t.date(), {})[t.hour] = k
    for n, d in enumerate(sorted(by_date)):
        hs = by_date[d]
        if not all(h in hs for h in NIGHT_UTC_HOURS):
            continue
        idx = [hs[h] for h in NIGHT_UTC_HOURS]
        Ts, Rs = T[idx], RH[idx]
        a = Ts.argmin(0)
        td = dewpoint_c(Ts, Rs)
        take = lambda arr: np.take_along_axis(arr, a[None], 0)[0]
        w0 = datetime(d.year, d.month, d.day, NIGHT_UTC_HOURS[0], tzinfo=timezone.utc)
        out.append(Night(
            k=len(out), utc_date=d, idx=idx, evening_peru=(peru(w0) - timedelta(days=1)).date(),
            window_start_utc=w0, window_end_utc=w0 + timedelta(hours=5),
            tmin=Ts.min(0), hmin=a, td_min=take(td), rh_min=take(Rs), h_lt0=(Ts <= 0).sum(0), h_lt2=(Ts <= 2).sum(0)))
    bundle._cache["nights"] = out
    return out


def future_nights(bundle: ForecastBundle, now_utc: datetime, max_n: int = 4) -> list[Night]:
    """Noches cuya ventana (01-06 h Perú) aún no terminó."""
    now_h = now_utc.replace(minute=0, second=0, microsecond=0)
    return [n for n in _nights(bundle) if n.window_end_utc >= now_h][:max_n]


def night_label(n: Night, now_utc: datetime) -> dict:
    """Etiqueta en lenguaje de campo. La 'noche' empieza la tarde anterior a la ventana 01-06 h."""
    start_peru = peru(n.window_start_utc)
    evening = (start_peru - timedelta(days=1)).date() if start_peru.hour < 12 else start_peru.date()
    today = peru(now_utc).date()
    in_progress = n.window_start_utc <= now_utc.replace(minute=0, second=0, microsecond=0) <= n.window_end_utc
    delta = (evening - today).days
    wd = DIAS[evening.weekday()]
    if is_stale_ref(now_utc):
        # pronóstico archivado: nunca decir "esta noche"/"hoy" de una fecha que ya pasó
        label, short = f"Noche del {wd} {evening.day} de {MESES[evening.month - 1]}", wd[:3].capitalize()
    elif in_progress:
        label, short = "Esta madrugada", "Ahora"
    elif delta == 0:
        label, short = "Esta noche", "Hoy"
    elif delta == 1:
        label, short = "Mañana en la noche", "Mañana"
    else:
        label, short = f"Noche del {wd}", wd[:3].capitalize()
    return {"label": label, "short": short, "evening_date": evening.isoformat(), "weekday": wd,
            "day_month": f"{evening.day} de {MESES[evening.month - 1]}", "in_progress": in_progress}


# ----------------------------------------------------------------------------- consultas por celda
def cell_night(n: Night, i: int, j: int) -> dict:
    tmin = float(n.tmin[i, j])
    td = float(n.td_min[i, j])
    c = classify_frost(tmin, td)
    return {
        "tmin_c": round(tmin, 1), "tmin_k": round(tmin + 273.15, 2), "dewpoint_c": round(td, 1),
        "rh_at_min": round(float(n.rh_min[i, j]), 0), "hours_below_0": int(n.h_lt0[i, j]),
        "hours_below_2": int(n.h_lt2[i, j]),
        "time_of_min_peru": hhmm(peru(n.window_start_utc + timedelta(hours=int(n.hmin[i, j])))),
        **c,
    }


def point_series(bundle: ForecastBundle, i: int, j: int) -> dict:
    T = bundle.t_c()[:, i, j]
    RH = bundle.rh()[:, i, j]
    W = bundle.wind_ms()[:, i, j]
    vpd = es_kpa(T) * (1 - RH / 100.0)
    return {"t": T, "rh": RH, "w_ms": W, "w_kmh": W * 3.6, "vpd": np.maximum(vpd, 0)}


def nearest_hour_index(bundle: ForecastBundle, now_utc: datetime) -> int:
    now_h = now_utc.replace(minute=0, second=0, microsecond=0)
    diffs = [abs((t - now_h).total_seconds()) for t in bundle.times_utc]
    return int(np.argmin(diffs))


SPIKE_C = 2.5


def flag_spikes(vals: list[float]) -> list[bool]:
    """Marca valores sueltos que se alejan más de 2,5 °C del promedio de sus dos vecinos horarios y vuelven enseguida.
    En el archivo actual ocurre a las 00 UTC (19:00 Perú) de cada día; nunca cae en la madrugada (06 a 11 UTC)."""
    out = [False] * len(vals)
    for q in range(1, len(vals) - 1):
        if abs(vals[q] - (vals[q - 1] + vals[q + 1]) / 2) > SPIKE_C and abs(vals[q - 1] - vals[q + 1]) < SPIKE_C:
            out[q] = True
    return out


def tonight_curve(bundle: ForecastBundle, n: Night, i: int, j: int) -> list[dict]:
    """T cada hora desde las 18:00 hasta las 08:00 (Perú) alrededor de la ventana n."""
    T = bundle.t_c()[:, i, j]
    RH = bundle.rh()[:, i, j]
    out = []
    start = n.window_start_utc - timedelta(hours=7)     # 06 UTC = 01:00 Perú; -7 h = 18:00 Perú
    for h in range(0, 15):
        t = start + timedelta(hours=h)
        for k, tt in enumerate(bundle.times_utc):
            if tt == t:
                out.append({"hour_peru": hhmm(peru(t)), "hour_utc": t.strftime("%H:%M"), "t_c": round(float(T[k]), 1),
                            "rh": round(float(RH[k]), 0), "in_window": n.window_start_utc <= t <= n.window_end_utc})
                break
    for o, f in zip(out, flag_spikes([o["t_c"] for o in out])):
        o["suspect"] = f
    return out


# ----------------------------------------------------------------------------- labores (fumigar / regar)
def _windows(hours: list[dict], min_len: int = 2) -> list[dict]:
    wins, cur = [], None
    for h in hours:
        if h["q"] is None:
            if cur:
                wins.append(cur)
                cur = None
            continue
        if cur and h["dt"] == cur["end_dt"] + timedelta(hours=1):
            cur["end_dt"] = h["dt"]
            cur["w"] = max(cur["w"], h["w"])
            cur["q"] = "aceptable" if "aceptable" in (cur["q"], h["q"]) else "ideal"
        else:
            if cur:
                wins.append(cur)
            cur = {"start_dt": h["dt"], "end_dt": h["dt"], "w": h["w"], "q": h["q"]}
    if cur:
        wins.append(cur)
    res = []
    for w in wins:
        n = int((w["end_dt"] - w["start_dt"]).total_seconds() // 3600) + 1
        if n >= min_len:
            res.append(w)
    return res


def _day_word(dt_peru: datetime, today: date) -> str:
    d = (dt_peru.date() - today).days
    return "Hoy" if d == 0 else "Mañana" if d == 1 else DIAS[dt_peru.weekday()].capitalize()


def labores(bundle: ForecastBundle, i: int, j: int, now_utc: datetime, pre_day: Optional[str], horizon_h: int = 40,
            frost_mornings: Optional[set] = None) -> dict:
    s = point_series(bundle, i, j)
    today = peru(now_utc).date()
    now_h = now_utc.replace(minute=0, second=0, microsecond=0)
    fm = frost_mornings or set()
    fum, irr = [], []
    for k, t in enumerate(bundle.times_utc):
        if t < now_h or t > now_h + timedelta(hours=horizon_h):
            continue
        p = peru(t)
        w, tc, rh, vpd = float(s["w_kmh"][k]), float(s["t"][k]), float(s["rh"][k]), float(s["vpd"][k])
        fq = None
        if (6 <= p.hour <= 10 or 16 <= p.hour <= 18) and w <= FUMIGATION_MAX_KMH and 4 <= tc <= 28:
            fq = "ideal" if (w <= FUMIGATION_IDEAL_KMH and rh >= 40 and tc <= 24) else "aceptable"
        if fq and p.date() in fm and p.hour < POST_FROST_HOUR:
            fq = None        # mañana después de una helada: las hojas siguen congeladas, se espera a que se derrita la escarcha
        fum.append({"dt": t, "peru": p, "q": fq, "w": w})
        iq = None
        if (5 <= p.hour <= 9 or 16 <= p.hour <= 18) and vpd <= 1.0 and w <= 20 and tc >= 3:
            iq = "ideal" if vpd <= 0.6 else "aceptable"
        irr.append({"dt": t, "peru": p, "q": iq, "w": w})

    def pack(wins):
        out = []
        for w in wins:
            a, b = peru(w["start_dt"]), peru(w["end_dt"]) + timedelta(hours=1)
            out.append({"start_peru": hhmm(a), "end_peru": hhmm(b), "day": _day_word(a, today),
                        "label": f"{_day_word(a, today)} de {hhmm(a)} a {hhmm(b)}",
                        "quality": w["q"], "wind_max_kmh": round(w["w"], 0), "post_frost": a.date() in fm and a.hour < 14,
                        "start_utc": w["start_dt"].strftime("%Y-%m-%dT%H:00Z"), "hours": int((w["end_dt"] - w["start_dt"]).total_seconds() // 3600) + 1})
        return out

    fw = pack(_windows(fum))
    iw = pack(_windows(irr))
    # ventana de riego preventivo (tarde antes de la helada): 15:00-17:00 si hay helada esta noche
    pre = None
    if pre_day:
        pre = {"label": f"{pre_day} de 15:00 a 17:00", "why": "El suelo húmedo guarda calor y suaviza la helada de la madrugada."}
    wind_now = float(s["w_kmh"][nearest_hour_index(bundle, now_utc)])
    return {
        "fumigation": {"max_kmh": FUMIGATION_MAX_KMH, "windows": fw[:3], "best": fw[0] if fw else None,
                       "rule": "No fumigar con viento mayor a 15 km/h ni de noche.",
                       "blocked_now": wind_now > FUMIGATION_MAX_KMH, "wind_now_kmh": round(wind_now, 0)},
        "irrigation": {"windows": iw[:3], "best": iw[0] if iw else None, "preventive": pre,
                       "rule": "Regar con aire poco seco (bajo VPD): temprano en la mañana o al caer la tarde."},
    }


# ----------------------------------------------------------------------------- acciones
def build_actions(night: dict, crop: dict, lab: dict, evening_label: str, later: Optional[list] = None,
                  hour: Optional[int] = None) -> list[dict]:
    """Qué hacer ahora. Distingue tres momentos: la helada ya está ocurriendo (madrugada en curso), cae esta noche
    (aún se puede cubrir antes del anochecer) o es una noche posterior (aviso adelantado)."""
    sev, kind = night["sev"], night["frost_type"]
    live = bool(night.get("in_progress"))
    late = (hour is not None) and hour >= 17 and not live
    acts: list[dict] = []
    if sev >= 2:
        if live:
            acts.append({"id": "cubrir", "icon": "shield-check", "priority": 1, "title": "Protege ahora lo que puedas",
                         "detail": f"Cubre con {crop['cover']}. Lo más frío suele ser poco antes de que salga el sol. Retira la cobertura después de las 8 de la mañana.",
                         "when": "Ahora"})
        else:
            acts.append({"id": "cubrir", "icon": "shield-check", "priority": 1,
                         "title": "Cubre tus cultivos ahora, antes de que baje más" if late else "Cubre tus cultivos antes de que oscurezca",
                         "detail": f"Usa {crop['cover']}. Retíralos después de las 8 de la mañana.",
                         "when": "Ahora" if late else "Antes de las 17:00"})
            pre = lab["irrigation"].get("preventive")
            if pre:
                acts.append({"id": "riego", "icon": "droplets", "priority": 2,
                             "title": "Riega ligero esta tarde" if pre["label"].startswith("Hoy") else f"Riega ligero ({pre['label'].split(' de ')[0].lower()} por la tarde)",
                             "detail": pre["why"], "when": pre["label"]})
        if kind == "negra":
            acts.append({"id": "invisible", "icon": "eye", "priority": 1,
                         "title": "No esperes ver escarcha",
                         "detail": "Con aire seco el frío quema las hojas sin dejar nada blanco. Protege aunque no veas hielo.",
                         "when": "Hasta el amanecer" if live else "Toda la noche"})
        else:
            acts.append({"id": "escarcha", "icon": "snowflake", "priority": 3,
                         "title": "Verás escarcha blanca al amanecer" if live else "Mañana verás escarcha blanca",
                         "detail": "No camines entre las plantas escarchadas hasta que salga el sol y se derrita.",
                         "when": "Al amanecer"})
    elif sev == 1:
        acts.append({"id": "preparar", "icon": "triangle-alert", "priority": 2,
                     "title": "Ten paja o costales a la mano" if (live or late) else "Prepara paja o costales por si acaso",
                     "detail": f"La noche estará cerca de 0 °C. Ten a la mano {crop['cover']}.",
                     "when": "Ahora" if (live or late) else "Antes de las 17:00"})
    else:
        acts.append({"id": "tranquilo", "icon": "shield-check", "priority": 3,
                     "title": "Noche tranquila",
                     "detail": "No hace falta cubrir. Vuelve a mirar mañana.", "when": "Hoy"})
    nxt = next((x for x in (later or []) if x["sev"] >= 2), None)
    if nxt and sev < 2:
        acts.append({"id": "aviso_proximo", "icon": "triangle-alert", "priority": 2,
                     "title": f"{nxt['label']}: helada {nxt['frost_type']}",
                     "detail": f"Mínima de {fmt_t(nxt['tmin_c'])} °C. Ese día ten listo {crop['cover']} y riega ligero por la tarde.",
                     "when": nxt["label"]})
    best = lab["fumigation"].get("best")
    if best:
        acts.append({"id": "fumigar", "icon": "spray-can", "priority": 3,
                     "title": f"Fumigar: {best['label'].lower()}",
                     "detail": (f"Viento suave (hasta {int(best['wind_max_kmh'])} km/h). Con más de 15 km/h el producto se va al aire."
                                + (" Después de una helada espera a que se derrita la escarcha: no fumigues plantas congeladas." if best.get("post_frost") else "")),
                     "when": best["label"]})
    else:
        acts.append({"id": "fumigar", "icon": "wind", "priority": 3,
                     "title": "No fumigar por ahora",
                     "detail": "El viento supera 15 km/h en las horas útiles. Espera un día más calmado.", "when": "Por ahora"})
    acts.sort(key=lambda a: a["priority"])
    return acts


# ----------------------------------------------------------------------------- narrativa
def frost_copy(night: dict) -> dict:
    sev, kind, tmin = night["sev"], night["frost_type"], night["tmin_c"]
    t = fmt_t(tmin)
    if sev == 0:
        return {"headline": "Noche tranquila, sin helada", "why": f"La mínima será de unos {t} °C. No hay riesgo para tus cultivos.",
                "badge": "Sin helada"}
    if sev == 1:
        return {"headline": f"Noche fría: bajará hasta {t} °C",
                "why": "Está cerca de congelar. Si el cielo se despeja puede bajar un poco más.", "badge": "Precaución"}
    if kind == "negra":
        return {"headline": f"Helada negra esta noche: {t} °C",
                "why": "El aire está muy seco. El frío quema las plantas sin dejar escarcha, por eso es más difícil de notar.",
                "badge": "Helada negra"}
    return {"headline": f"Helada blanca esta noche: {t} °C",
            "why": "El aire está húmedo. El agua se congela y deja escarcha blanca sobre hojas y pasto.", "badge": "Helada blanca"}


def preventive_alert(night: dict, nl: dict, now_utc: datetime, n: Night) -> dict:
    sev, kind = night["sev"], night["frost_type"]
    if sev < 2:
        return {"active": False, "message": "", "since_peru": "", "hours_to_window": 0, "invisible": False}
    lead = max(0, int((n.window_start_utc - now_utc).total_seconds() // 3600))
    peru_now = peru(now_utc)
    live = bool(night.get("in_progress"))
    if live and kind == "negra":
        msg = "Se espera helada negra esta madrugada. No deja escarcha visible. Si puedes, protege ahora tus cultivos."
    elif live:
        msg = "Se espera helada blanca esta madrugada. Si puedes, cubre ahora lo que alcances."
    elif kind == "negra":
        msg = ("Aviso desde la tarde: se espera helada negra. No dejará escarcha visible, así que protege antes de "
               "que oscurezca.")
    else:
        msg = "Aviso desde la tarde: se espera helada blanca. Cubre y riega ligero antes de las 17:00."
    since = "ahora" if live else ("14:00" if peru_now.hour >= 14 or lead > 0 else "ahora")
    return {"active": True, "message": msg, "since_peru": f"{since}", "hours_to_window": lead, "invisible": kind == "negra"}


# ----------------------------------------------------------------------------- sembrar
def _altitude_note(alt: float, crop: dict) -> dict:
    lo, hi = crop["alt"]
    if alt < lo:
        return {"ok": False, "msg": f"Estás a {int(alt)} m, más bajo que lo ideal para {crop['short'].lower()} ({lo} a {hi} m)."}
    if alt > hi:
        return {"ok": False, "msg": f"Estás a {int(alt)} m, más alto que lo ideal para {crop['short'].lower()} ({lo} a {hi} m)."}
    return {"ok": True, "msg": f"Altitud adecuada ({lo} a {hi} m)."}


def _season_note(now_utc: datetime, crop: dict) -> dict:
    m = peru(now_utc).month
    ok = m in crop["months"]
    names = ", ".join(MESES[x - 1] for x in crop["months"])
    return {"ok": ok, "msg": ("Estamos en campaña de siembra." if ok else "Fuera de la campaña habitual.") + f" Referencia: {names}."}


def region_cells(bundle: ForecastBundle, i: int, j: int, crop: dict, radius: int = AREA_RADIUS_CELLS) -> list[tuple[int, int]]:
    dem = bundle.terrain.dem
    lo, hi = crop["alt"]
    cells = []
    for a in range(max(0, i - radius), min(70, i + radius + 1)):
        for b in range(max(0, j - radius), min(35, j + radius + 1)):
            if math.hypot(a - i, b - j) <= radius and lo - 200 <= dem[a, b] <= hi + 200:
                cells.append((a, b))
    return cells


def worst_tmin(nights: list[Night], count: int = SOWING_LOOKAHEAD_NIGHTS) -> np.ndarray:
    use = nights[:count]
    return np.min(np.stack([n.tmin for n in use]), axis=0)


def _split_ten(frac_p: float, frac_r: float) -> tuple[int, int, int]:
    raw = [frac_p * 10, (1 - frac_p - frac_r) * 10, frac_r * 10]
    base = [int(x) for x in raw]
    rest = 10 - sum(base)
    for idx in sorted(range(3), key=lambda x: raw[x] - base[x], reverse=True)[:rest]:
        base[idx] += 1
    return base[0], base[1], base[2]


def cell_risk_grid(bundle: ForecastBundle, nights: list[Night], crop: dict, night_index: Optional[int] = None) -> np.ndarray:
    """Clase por celda: -1 fuera de altitud, 0 protegida, 1 cuidado, 2 en riesgo."""
    if night_index is None:
        tm = worst_tmin(nights)
    else:
        tm = nights[min(night_index, len(nights) - 1)].tmin
    cls = np.full(tm.shape, 0, dtype=np.int8)
    cls[tm < crop["crit_c"] + crop["margin_c"]] = 1
    cls[tm <= crop["crit_c"]] = 2
    lo, hi = crop["alt"]
    dem = bundle.terrain.dem
    cls[(dem < lo - 200) | (dem > hi + 200)] = -1
    return cls


def cold_pool_grid(bundle: ForecastBundle) -> np.ndarray:
    T = bundle.terrain
    return (T.tpi3 < COLD_POOL_TPI3_M) & (T.slope < COLD_POOL_MAX_SLOPE)


def name_place(bundle: ForecastBundle, i: int, j: int, ref_lat: float, ref_lon: float) -> dict:
    T = bundle.terrain
    lat, lon = float(T.lats[i]), float(T.lons[j])
    best = min(REFERENCE_PLACES, key=lambda p: haversine_km(lat, lon, p[1], p[2]))
    d = haversine_km(lat, lon, best[1], best[2])
    brg = bearing_deg(best[1], best[2], lat, lon)
    where = f"cerca de {best[0]}" if d < 2.5 else f"al {bearing_name(brg)} de {best[0]} (a {d:.0f} km)"
    dist_ref = haversine_km(ref_lat, ref_lon, lat, lon)
    return {"where": where, "ref": best[0], "dist_ref_km": round(dist_ref, 1),
            "dir_ref": bearing_name(bearing_deg(ref_lat, ref_lon, lat, lon)), "lat": round(lat, 4), "lon": round(lon, 4)}


def plan_b(bundle: ForecastBundle, nights: list[Night], crop: dict, i: int, j: int, ref_lat: float, ref_lon: float,
           radius_cells: int = 4) -> Optional[dict]:
    T = bundle.terrain
    tm = worst_tmin(nights)
    here = float(tm[i, j])
    cp = cold_pool_grid(bundle)
    lo, hi = crop["alt"]
    best, best_score = None, -1e9
    for a in range(max(0, i - radius_cells), min(70, i + radius_cells + 1)):
        for b in range(max(0, j - radius_cells), min(35, j + radius_cells + 1)):
            dist = math.hypot(a - i, b - j)
            if dist < 1 or dist > radius_cells:
                continue
            if not (lo <= T.dem[a, b] <= hi):
                continue
            if cp[a, b]:
                continue
            gain = float(tm[a, b]) - here
            if gain < 1.2 or crop_state(float(tm[a, b]), crop) == "riesgo":
                continue
            score = gain - 0.15 * dist
            if score > best_score:
                best, best_score = (a, b), score
    if not best:
        return None
    a, b = best
    lat1, lon1 = float(T.lats[i]), float(T.lons[j])
    lat2, lon2 = float(T.lats[a]), float(T.lons[b])
    d_alt = float(T.dem[a, b] - T.dem[i, j])
    if d_alt < -60:
        reason = f"Es más baja ({abs(int(d_alt))} m menos): el aire frío baja por la ladera y aquí es menos intenso."
    elif T.slope[a, b] >= 4:
        reason = "Tiene ladera: el aire frío escurre hacia abajo y no se queda sobre las plantas."
    else:
        reason = "La temperatura mínima esperada es más alta que en tu chacra."
    nm = name_place(bundle, a, b, ref_lat, ref_lon)
    return {
        "cell": [a, b], "lat": round(lat2, 4), "lon": round(lon2, 4), "alt_m": int(T.dem[a, b]),
        "tmin_c": round(float(tm[a, b]), 1), "gain_c": round(float(tm[a, b]) - here, 1),
        "distance_km": round(haversine_km(lat1, lon1, lat2, lon2), 1),
        "direction": bearing_name(bearing_deg(lat1, lon1, lat2, lon2)), "reason": reason, "where": nm["where"],
        "alt_delta_m": int(d_alt),
    }


def sowing_advice(bundle: ForecastBundle, i: int, j: int, crop_id: str, now_utc: datetime, ref_lat: float, ref_lon: float,
                  town_alt: Optional[float] = None) -> dict:
    crop = CROPS[crop_id]
    nights = future_nights(bundle, now_utc, 4)
    alt = float(town_alt if town_alt else bundle.terrain.dem[i, j])
    stale = is_stale_ref(now_utc)       # pronóstico archivado: no se puede hablar de "hoy"
    per = []
    for n in nights:
        cn = cell_night(n, i, j)
        st = crop_state(cn["tmin_c"], crop)
        lab = night_label(n, now_utc)
        when = "hoy" if lab["short"] in ("Hoy", "Ahora") else "mañana" if lab["short"] == "Mañana" else f"el {lab['weekday']}"
        per.append({"label": lab["label"], "short": lab["short"], "day_month": lab["day_month"], "when": when, **cn, "state": st,
                    "margin_c": round(cn["tmin_c"] - crop["crit_c"], 1)})
    season = _season_note(now_utc, crop)
    altn = _altitude_note(alt, crop)
    risky = [k for k, p in enumerate(per) if p["state"] == "riesgo"]
    caution = [k for k, p in enumerate(per) if p["state"] == "cuidado"]
    safe_from = None
    if risky:
        last = max(risky)
        if last + 1 < len(per):
            safe_from = per[last + 1]
    cname = crop["name"]
    if not season["ok"]:
        status, head = "fuera_campana", f"Fuera de campaña para {crop['short'].lower()}"
        detail = "No es la época habitual de siembra. Si igual vas a sembrar, mira la helada de las próximas noches."
    elif risky and risky[0] <= 1:
        p = per[risky[0]]
        kind = "negra" if p["frost_type"] == "negra" else "blanca"
        status, head = "esperar", f"Espera para sembrar {crop['short'].lower()}"
        detail = f"{p['label']} se espera helada {kind} de {fmt_t(p['tmin_c'])} °C: dañaría los brotes ({crop['stage']})."
        detail += (f" Podrías sembrar desde {safe_from['when']}, cuando pase el frío." if safe_from else
                   f" Mira de nuevo mañana; el pronóstico llega a {len(per)} noche{'s' if len(per) != 1 else ''}.")
    elif risky or caution:
        k = (risky or caution)[0]
        p = per[k]
        status, head = "cuidado", f"Siembra con cuidado: {p['label'].lower()} baja a {fmt_t(p['tmin_c'])} °C"
        detail = "Puedes sembrar, pero ese día cubre o riega ligero por la tarde. Revisa el Plan B si tu chacra es una hondonada."
    else:
        status = "sembrar"
        head = f"Se podría sembrar {crop['short'].lower()}" if stale else f"Puedes sembrar {crop['short'].lower()} hoy"
        detail = f"Las próximas {len(per)} noches no bajan lo suficiente para dañar {crop['stage']}."
    if stale:   # honestidad: el consejo sale de un pronóstico viejo y así se dice (en pantalla y en la voz)
        p0 = peru(now_utc)
        head = f"Con el pronóstico del {p0.day} de {MESES[p0.month - 1]}: " + head[:1].lower() + head[1:]
        detail += " Ese pronóstico no es el de hoy: vuelve a mirar cuando se actualice."

    cells = region_cells(bundle, i, j, crop)
    sacks = None
    if cells:
        tm = worst_tmin(nights)
        states = [crop_state(float(tm[a, b]), crop) for a, b in cells]
        fp = states.count("protegido") / len(states)
        fr = states.count("riesgo") / len(states)
        p, c, r = _split_ten(fp, fr)
        sacks = {"total": 10, "protected": p, "caution": c, "at_risk": r, "cells": len(cells),
                 "radius_km": AREA_RADIUS_CELLS * 3,
                 "note": f"De cada 10 sacos de semilla de {crop['short'].lower()}, {p} irían a zonas protegidas "
                         f"en {AREA_RADIUS_CELLS * 3} km a la redonda y {r} quedarían en riesgo."}
    pb = None
    if status in ("esperar", "cuidado") or (sacks and sacks["at_risk"] >= 3):
        pb = plan_b(bundle, nights, crop, i, j, ref_lat, ref_lon)
    return {
        "crop": {"id": crop_id, "name": cname, "short": crop["short"], "crit_c": crop["crit_c"], "margin_c": crop["margin_c"],
                 "stage": crop["stage"], "alt_range": list(crop["alt"])},
        "decision": {"status": status, "headline": head, "detail": detail,
                     "safe_from": safe_from["label"] if safe_from else None},
        "nights": per, "sacks": sacks, "plan_b": pb, "season": season, "altitude": altn,
        "disclaimer": "Referencial. Confirma con tu técnico agrario (INIA, AgroRural) antes de decidir.",
    }


def topography(bundle: ForecastBundle, crop_id: str, now_utc: datetime, ref_lat: float, ref_lon: float, ci: int, cj: int,
               night_index: Optional[int] = None) -> dict:
    crop = CROPS[crop_id]
    T = bundle.terrain
    nights = future_nights(bundle, now_utc, 4)
    cls = cell_risk_grid(bundle, nights, crop, night_index)
    tm = worst_tmin(nights) if night_index is None else nights[min(night_index, len(nights) - 1)].tmin
    cp = cold_pool_grid(bundle)
    lo, hi = crop["alt"]
    # distancia al distrito en km
    ii, jj = np.meshgrid(np.arange(70), np.arange(35), indexing="ij")
    dkm = np.hypot(ii - ci, jj - cj) * 3.0

    def pick(mask: np.ndarray, key: np.ndarray, k: int, sep: int = 3):
        cand = np.argwhere(mask)
        if len(cand) == 0:
            return []
        order = np.argsort(key[mask])
        chosen: list[tuple[int, int]] = []
        for o in order:
            a, b = cand[o]
            if all(math.hypot(a - x, b - y) >= sep for x, y in chosen):
                chosen.append((int(a), int(b)))
            if len(chosen) >= k:
                break
        return chosen

    near = dkm <= NEAR_ZONES_KM
    inalt = (T.dem >= lo) & (T.dem <= hi)
    nearby = near & inalt
    # sin helada que dañe este cultivo en ningún cuadro cercano: "mejores zonas" solo sería un ranking de calor
    no_frost_nearby = bool(nearby.any() and not (nearby & (cls >= 1)).any())
    safe_mask = near & inalt & (cls == 0) & (~cp)
    avoid_mask = near & inalt & ((cls == 2) | ((cls == 1) & cp))
    safe_cells = pick(safe_mask, -tm + 0.12 * dkm, 3)
    safe_kind = "protegida"
    if not safe_cells:   # ninguna zona protegida: mostrar las menos expuestas (con cuidado)
        safe_cells = pick(near & inalt & (cls <= 1) & (~cp), -tm + 0.12 * dkm, 3)
        safe_kind = "menos_expuesta"
    avoid_cells = pick(avoid_mask, tm, 3)

    def describe(a: int, b: int, kind: str) -> dict:
        nm = name_place(bundle, a, b, ref_lat, ref_lon)
        if kind == "safe":
            why = ("Ladera con salida para el aire frío." if T.slope[a, b] >= 4 else "Zona templada para la altitud.")
            if safe_kind == "menos_expuesta":
                why = "Menos fría que su entorno, aunque aún con riesgo. " + why
        else:
            why = ("Hondonada: el aire frío se acumula aquí." if cp[a, b] else "Zona alta y expuesta: baja mucho de noche.")
        return {"cell": [a, b], "where": nm["where"], "lat": nm["lat"], "lon": nm["lon"], "alt_m": int(T.dem[a, b]),
                "tmin_c": round(float(tm[a, b]), 1), "distance_km": nm["dist_ref_km"], "direction": nm["dir_ref"],
                "slope_deg": round(float(T.slope[a, b]), 0), "why": why}

    pb = plan_b(bundle, nights, crop, ci, cj, ref_lat, ref_lon)
    n_nights = min(SOWING_LOOKAHEAD_NIGHTS, len(nights))
    miles = lambda v: f"{int(v):,}".replace(",", " ")
    criteria = [
        f"Cultivo: {crop['name']}. Se daña con {fmt_t(crop['crit_c'], 0)} °C o menos; queda \"con cuidado\" si la mínima está a menos de {int(crop['margin_c'])} °C sobre ese límite.",
        f"Altura: solo cuadros entre {miles(lo)} y {miles(hi)} m, que es donde se da {crop['short'].lower()}.",
        (f"Temperatura: la noche más fría de las próximas {n_nights} noches en cada cuadro de 3 km (pronóstico del modelo)." if night_index is None
         else "Temperatura: la noche que viene en cada cuadro de 3 km (pronóstico del modelo)."),
        f"Cercanía: solo cuadros a {NEAR_ZONES_KM} km o menos de tu chacra.",
        "Hondonadas: se evitan, porque ahí se acumula el aire frío (cuadros más bajos que su entorno y casi planos).",
        "Orden: primero la mínima más alta y, a igual temperatura, el más cercano. Se muestran hasta 3, separados entre sí.",
    ]
    return {
        "crop_name": crop["name"], "radius_km": NEAR_ZONES_KM, "criteria": criteria, "no_frost_nearby": no_frost_nearby,
        "nearby_cells": int(nearby.sum()), "alt_range": [int(lo), int(hi)],
        "crop_id": crop_id, "night_index": night_index, "basis": f"peor de las próximas {min(SOWING_LOOKAHEAD_NIGHTS, len(nights))} noches" if night_index is None else "una noche",
        "risk": cls.astype(int).flatten().tolist(),
        "tmin": np.round(tm, 1).flatten().tolist(),
        "cold_pool": cp.astype(int).flatten().tolist(),
        "safe": [describe(a, b, "safe") for a, b in safe_cells], "safe_kind": safe_kind,
        "avoid": [describe(a, b, "avoid") for a, b in avoid_cells],
        "plan_b": pb,
        "counts": {"protected": int((cls == 0).sum()), "caution": int((cls == 1).sum()), "risk": int((cls == 2).sum()),
                   "out_of_range": int((cls == -1).sum())},
        "legend": [{"cls": 0, "label": "Protegida"}, {"cls": 1, "label": "Con cuidado"}, {"cls": 2, "label": "En riesgo"},
                   {"cls": -1, "label": "Altitud no ideal"}],
        "terrain_cells": {"cold_pool_total": int(cp.sum())},
    }


# ----------------------------------------------------------------------------- home
def home(bundle: ForecastBundle, i: int, j: int, crop_id: str, now_utc: datetime, ref_lat: float, ref_lon: float) -> dict:
    crop = CROPS[crop_id]
    nights = future_nights(bundle, now_utc, 4)
    items = []
    for n in nights:
        cn = cell_night(n, i, j)
        lab = night_label(n, now_utc)
        items.append({**lab, **cn, "crop_state": crop_state(cn["tmin_c"], crop)})
    first = nights[0]
    tonight = {**items[0]}
    tonight.update(frost_copy(items[0]))
    tonight["window_peru"] = "01:00 a 06:00"
    tonight["window_utc"] = "06:00 a 11:00"
    tonight["curve"] = tonight_curve(bundle, first, i, j)
    tonight["crop_state"] = items[0]["crop_state"]
    now_p = peru(now_utc)
    tgt = next((it for it in items if it["is_frost"] and not it["in_progress"]), None)
    pre_day = None
    if tgt:
        d_ev = (date.fromisoformat(tgt["evening_date"]) - now_p.date()).days
        if not (d_ev == 0 and now_p.hour >= 17):          # a las 17:00 ya pasó la hora de regar
            pre_day = "Hoy" if d_ev == 0 else "Mañana" if d_ev == 1 else DIAS[date.fromisoformat(tgt["evening_date"]).weekday()].capitalize()
    # mañanas (fecha de Perú) que siguen a una madrugada con helada, incluida la que acaba de terminar
    frost_mornings = {peru(n.window_start_utc).date() for n in _nights(bundle) if cell_night(n, i, j)["sev"] >= 2}
    lab = labores(bundle, i, j, now_utc, pre_day, frost_mornings=frost_mornings)
    s = point_series(bundle, i, j)
    k0 = nearest_hour_index(bundle, now_utc)
    now_peru = peru(now_utc)
    cond = {"t_c": round(float(s["t"][k0]), 1), "rh": round(float(s["rh"][k0]), 0), "wind_kmh": round(float(s["w_kmh"][k0]), 0),
            "wind_ms": round(float(s["w_ms"][k0]), 1), "vpd_kpa": round(float(s["vpd"][k0]), 2)}
    pre = preventive_alert(items[0], items[0], now_utc, first)
    acts = build_actions(items[0], crop, lab, items[0]["label"], items[1:], now_peru.hour)
    return {
        "now_peru": now_peru.strftime("%H:%M"), "date_peru": f"{DIAS[now_peru.weekday()].capitalize()} {now_peru.day} de {MESES[now_peru.month - 1]}",
        "tonight": tonight, "preventive": pre, "actions": acts, "nights": items, "conditions": cond, "labores": lab,
        "crop": {"id": crop_id, "name": crop["name"], "short": crop["short"]},
    }


# ----------------------------------------------------------------------------- extras de la pantalla Hoy
def _day_tag(p: datetime, today: date, stale: bool) -> str:
    if stale:
        return f"{DIAS[p.weekday()][:3].capitalize()} {p.day}"
    d = (p.date() - today).days
    return "Hoy" if d == 0 else "Mañana" if d == 1 else f"{DIAS[p.weekday()][:3].capitalize()} {p.day}"


def _hour12(p: datetime) -> str:
    h = p.hour % 12 or 12
    return f"{h}:{p.minute:02d} {'a. m.' if p.hour < 12 else 'p. m.'}"


def forecaster_reading(bundle: ForecastBundle, pts: list[dict], ks: list[int], pool: list[int], c: int) -> list[str]:
    """Lectura breve tipo pronosticador, calculada solo con las horas del modelo (sin probabilidades inventadas).

    Dice qué condiciones acompañan a la hora más fría, cómo se comparan las madrugadas y cuándo se entibia."""
    out: list[str] = []
    cp = pts[c]
    rh, w = int(round(cp["rh"])), int(round(cp["wind_kmh"]))
    if cp["t_c"] > 4.0:
        out.append(f"La hora más fría ({fmt_t(cp['t_c'])} °C) queda lejos del punto de helada: en este pronóstico no hay condiciones para que hiele.")
    elif rh <= 55 and w <= 8:
        out.append(f"A esa hora el aire está seco (humedad {rh} %) y casi sin viento ({w} km/h): el suelo pierde calor sin que nada lo frene. "
                   "Es el patrón típico de las noches de helada.")
    elif w >= 15:
        out.append(f"A esa hora sopla {w} km/h: el viento mezcla el aire y suaviza el frío, así que el riesgo de helada baja aunque la temperatura sea baja.")
    else:
        out.append(f"A esa hora la humedad es {rh} % y el viento {w} km/h: condiciones intermedias, ni las más favorables ni las peores para helar.")
    groups: dict[str, list[int]] = {}
    for q in pool:
        groups.setdefault(pts[q]["day"], []).append(q)
    mins = [(d, min(pts[q]["t_c"] for q in qs)) for d, qs in groups.items()]
    if len(mins) >= 2:
        (d1, m1), (d2, m2) = mins[0], mins[1]
        diff = m2 - m1
        if abs(diff) < 1.0:
            out.append(f"Las dos madrugadas serán parecidas: {fmt_t(m1)} °C ({d1}) y {fmt_t(m2)} °C ({d2}).")
        elif diff < 0:
            out.append(f"La segunda madrugada ({d2}) será más fría que la primera ({d1}): {fmt_t(m2)} °C frente a {fmt_t(m1)} °C.")
        else:
            out.append(f"La segunda madrugada ({d2}) será más templada que la primera ({d1}): {fmt_t(m2)} °C frente a {fmt_t(m1)} °C.")
    for q in range(c + 1, len(pts)) if cp["t_c"] < 5.0 else []:
        if not pts[q]["suspect"] and pts[q]["t_c"] >= 5.0:
            out.append(f"Después de la hora más fría, la temperatura pasa de 5 °C hacia las {_hour12(peru(bundle.times_utc[ks[q]]))}".rstrip(".") + ".")
            break
    if len(pts) > 24:
        out.append("Confianza: las primeras 24 horas son las más firmes; la segunda madrugada tiene más margen de error, "
                   "así que vuelve a mirar el aviso mañana. Esto es un pronóstico del modelo, no una certeza.")
    return out


def outlook_48h(bundle: ForecastBundle, i: int, j: int, now_utc: datetime) -> dict:
    """Serie hora por hora (hasta 48 h) en la chacra y la madrugada más fría.

    La helada se define sobre la madrugada (01 a 06 h de Perú), igual que en el resto del motor: por eso el
    titular y el conteo de horas usan solo esas horas, y una hora suelta fuera de la madrugada no dispara alarmas."""
    s = point_series(bundle, i, j)
    k0 = nearest_hour_index(bundle, now_utc)
    today, stale = peru(now_utc).date(), is_stale_ref(now_utc)
    start = k0
    cur = future_nights(bundle, now_utc, 1)
    if cur and cur[0].window_start_utc <= now_utc.replace(minute=0, second=0, microsecond=0):
        for k, t in enumerate(bundle.times_utc):          # madrugada en curso: se incluyen sus primeras horas (ya pasaron)
            if t == cur[0].window_start_utc:
                start = min(k0, k)
                break
    pts, ks = [], []
    for k in range(start, min(len(bundle.times_utc), start + 48)):
        t = bundle.times_utc[k]
        p = peru(t)
        pts.append({"hour_peru": f"{_day_tag(p, today, stale)} {hhmm(p)}", "hour_utc": t.strftime("%H:%M"), "h": p.hour,
                    "day": _day_tag(p, today, stale), "t_c": round(float(s["t"][k]), 1), "rh": round(float(s["rh"][k]), 0),
                    "wind_kmh": round(float(s["w_kmh"][k]), 0), "in_window": t.hour in NIGHT_UTC_HOURS})
        ks.append(k)
    for q, f in zip(pts, flag_spikes([q["t_c"] for q in pts])):
        q["suspect"] = f
    if not pts:
        return {"points": [], "coldest": None, "coldest_idx": None, "now_idx": None, "hours_below_0": 0, "hours_below_2": 0, "headline": "Sin horas de pronóstico."}
    pool = [q for q in range(len(pts)) if pts[q]["in_window"] and not pts[q]["suspect"]] or [q for q in range(len(pts)) if not pts[q]["suspect"]] or list(range(len(pts)))
    c = min(pool, key=lambda q: pts[q]["t_c"])
    cp = pts[c]
    b0 = sum(1 for q in pool if pts[q]["t_c"] <= FROST_C)
    b2 = sum(1 for q in pool if pts[q]["t_c"] <= PRECAUTION_C)
    pc = peru(bundle.times_utc[ks[c]])
    d = (pc.date() - today).days
    where = ("el " + DIAS[pc.weekday()] + f" {pc.day}") if (stale or d not in (0, 1)) else ("hoy" if d == 0 else "mañana")
    if b0:
        tail = f"En la madrugada habrá {b0} hora{'s' if b0 != 1 else ''} bajo 0 °C."
    elif b2:
        tail = f"{b2} hora{'s' if b2 != 1 else ''} de madrugada bajo 2 °C, sin llegar a helar."
    else:
        tail = "Ninguna madrugada baja de 2 °C: no hay riesgo de helada."
    return {"points": pts, "coldest_idx": c, "now_idx": (None if stale else k0 - start),
            "coldest": {"hour_peru": cp["hour_peru"], "t_c": cp["t_c"], "wind_kmh": cp["wind_kmh"], "rh": cp["rh"]},
            "hours_below_0": b0, "hours_below_2": b2,
            "headline": f"La madrugada más fría será {where} a las {_hour12(pc)}: {fmt_t(cp['t_c'])} °C. {tail}",
            "discussion": forecaster_reading(bundle, pts, ks, pool, c)}


def model_vs_gfs(bundle: ForecastBundle, night: Night, i: int, j: int) -> dict:
    """Mínima de la primera noche en la chacra: modelo de 3 km frente al GFS global de 27 km."""
    g = bundle.gfs_on_wrf[night.idx, i, j, 1] - 273.15
    gmin, mmin = float(np.min(g)), float(night.tmin[i, j])
    diff = round(mmin - gmin, 1)
    if abs(diff) < 0.5:
        text = "El modelo de 3 km y el GFS de 27 km coinciden en tu chacra."
    else:
        text = (f"El modelo de 3 km ve tu chacra {fmt_t(abs(diff))} °C {'más fría' if diff < 0 else 'más cálida'} que el GFS de 27 km: "
                f"toma en cuenta el relieve de tu quebrada, que el GFS no distingue.")
    return {"model_tmin_c": round(mmin, 1), "gfs_tmin_c": round(gmin, 1), "diff_c": diff, "text": text}


def reminders_for(home_payload: dict, now_real: datetime) -> list[dict]:
    """Recordatorios para el calendario del celular. Solo eventos futuros respecto al reloj REAL: con un pronóstico
    archivado no hay nada que recordar. Cubre las próximas 2 noches con helada (y la paja a la mano si solo hay frío)."""
    out: list[dict] = []

    def add(rid: str, title: str, detail: str, start: datetime, mins: int, alarm: int = 20):
        if start > now_real + timedelta(minutes=5):
            out.append({"id": rid, "title": title, "detail": detail, "start_utc": start.strftime("%Y-%m-%dT%H:%M:00Z"),
                        "minutes": mins, "alarm_min": alarm})

    cold = 0
    for idx, nt in enumerate(home_payload["nights"][:3]):
        if nt["sev"] < 1:
            continue
        try:
            ev = datetime.strptime(nt["evening_date"], "%Y-%m-%d").replace(tzinfo=timezone.utc)   # tarde antes de la madrugada
        except Exception:
            continue
        lima = lambda h, m=0, ev=ev: ev + timedelta(hours=h + 5, minutes=m)          # hora de Perú -> UTC
        tag = ev.strftime("%m%d")
        if nt["sev"] >= 2 and cold < 2:
            cold += 1
            add(f"regar-{tag}", "AllpaVoz: regar ligero", "El suelo húmedo guarda calor y suaviza la helada de la madrugada.", lima(15), 120, 15)
            add(f"cubrir-{tag}", "AllpaVoz: cubrir los cultivos antes de que oscurezca",
                f"{nt['label']}: helada {nt['frost_type']}, mínima de {fmt_t(nt['tmin_c'])} °C. Usa paja de ichu o costalillos.", lima(16, 30), 30, 30)
            add(f"retirar-{tag}", "AllpaVoz: retirar la paja de los cultivos", "Retírala después de las 8 de la mañana, cuando salga el sol.", lima(32), 30, 10)
        elif nt["sev"] == 1 and idx == 0:
            add(f"paja-{tag}", "AllpaVoz: dejar paja o costales a la mano", f"Noche fría, mínima de {fmt_t(nt['tmin_c'])} °C: cerca de congelar.", lima(16, 30), 30, 30)
    best = home_payload["labores"]["fumigation"].get("best")
    if best and best.get("start_utc"):
        st = datetime.strptime(best["start_utc"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)
        add("fumigar-" + st.strftime("%m%d"), "AllpaVoz: hora buena para fumigar",
            f"{best['label']}, viento suave (hasta {int(best['wind_max_kmh'])} km/h). No fumigues con más de 15 km/h.", st, best["hours"] * 60, 30)
    out.sort(key=lambda r: r["start_utc"])
    return out


def share_text(home_payload: dict, district_name: str, now_utc: datetime) -> str:
    """Aviso corto para WhatsApp (sin enlace: el cliente agrega el de la app)."""
    t = home_payload["tonight"]
    if t["sev"] >= 2:
        line = f"{t['label']}: helada {t['frost_type']} ({t['level_name'].replace('Helada ', '')}), mínima {fmt_t(t['tmin_c'])} °C."
    elif t["sev"] == 1:
        line = f"{t['label']}: noche fría, mínima {fmt_t(t['tmin_c'])} °C. Tengan paja a la mano."
    else:
        line = f"{t['label']}: sin helada, mínima {fmt_t(t['tmin_c'])} °C."
    parts = [f"*AllpaVoz 3K · {district_name}*"]
    if is_stale_ref(now_utc):
        p = peru(now_utc)
        parts.append(f"_Pronóstico del {p.day} de {MESES[p.month - 1]}, no es de hoy._")
    parts.append(line)
    parts += [f"• {a['title']}" for a in home_payload["actions"][:3]]
    return "\n".join(parts)


STATE_TEXT = {"protegido": "Tranquilo", "cuidado": "Con cuidado", "riesgo": "En riesgo"}


def crops_overview(bundle: ForecastBundle, i: int, j: int, now_utc: datetime, ref_lat: float, ref_lon: float, town_alt: float) -> list[dict]:
    """Un renglón por cultivo para la chacra elegida: semáforo de las próximas noches."""
    out = []
    for cid, crop in CROPS.items():
        r = sowing_advice(bundle, i, j, cid, now_utc, ref_lat, ref_lon, town_alt)
        per = r["nights"]
        worst = min(per, key=lambda q: q["tmin_c"]) if per else None
        d = r["decision"]
        if not r["altitude"]["ok"]:
            st, txt = "fuera", "Altitud no ideal"
        elif d["status"] == "fuera_campana":
            st, txt = "fuera", "Fuera de campaña"
        else:
            st = worst["state"] if worst else "protegido"
            txt = STATE_TEXT[st]
        out.append({"id": cid, "name": crop["name"], "short": crop["short"], "state": st, "label": txt,
                    "tmin_c": worst["tmin_c"] if worst else None, "when": worst["label"] if worst else None,
                    "headline": d["headline"], "sow_status": d["status"], "alt_range": list(crop["alt"])})
    return out


# ----------------------------------------------------------------------------- voz y boletín
def _fum_phrase(lab: dict) -> tuple[str, str]:
    b = lab["fumigation"].get("best")
    if not b:
        return ("Para fumigar: hoy el viento es fuerte, mejor esperen un día más calmado.",
                "Kunan wayra sinchi; fumigaychikmi mana. Hukniq punchawta suyaychik.")
    a, z = int(b["start_peru"][:2]), int(b["end_peru"][:2])
    day = b["day"].lower()
    es = f"Para fumigar, lo mejor es {day} {_say_range(a, z)}, con viento suave."
    qu = f"Fumigaychik {_day_qu(day)} {a} urapita {z} urakama, wayra ichik kaptin."
    return es, qu


def _day_qu(day: str) -> str:
    return {"hoy": "kunan", "mañana": "paqas"}.get(day, day)


def _say_range(h1: int, h2: int) -> str:
    a, b = say_hour(h1), say_hour(h2)
    if h1 != 12 and h2 != 12 and a.split(" de ", 1)[-1] == b.split(" de ", 1)[-1]:
        a = a.split(" de ", 1)[0]
    return f"entre {a} y {b}"


def compose_bulletin(district_name: str, home_payload: dict, sowing: dict, community: dict, now_utc: datetime) -> dict:
    n = home_payload["tonight"]
    lab = home_payload["labores"]
    now_p = peru(now_utc)
    fecha = f"{DIAS[now_p.weekday()]} {now_p.day} de {MESES[now_p.month - 1]}"
    sev, kind, tmin = n["sev"], n["frost_type"], n["tmin_c"]
    crop = sowing["crop"]
    # --- castellano
    if sev == 0:
        f_es = "Esta noche no se espera helada. La temperatura mínima será de " + say_t(tmin) + "."
    elif sev == 1:
        f_es = "Esta noche estará fría, cerca de congelar: la mínima llegaría a " + say_t(tmin) + ". Tengan paja lista."
    elif kind == "negra":
        f_es = (f"Atención. Esta madrugada se espera helada negra, con una mínima de {say_t(tmin)}, "
                f"{_say_range(1, 6)}. No dejará escarcha blanca, pero igual quema las plantas.")
    else:
        f_es = (f"Atención. Esta madrugada se espera helada blanca, con una mínima de {say_t(tmin)}, "
                f"{_say_range(1, 6)}. Se verá escarcha sobre las hojas.")
    a_es = ("Antes de las 5 de la tarde, cubran los cultivos con paja o costalillos y rieguen ligero." if sev >= 2
            else "No hace falta cubrir los cultivos esta noche." if sev == 0 else "Dejen paja o costales a la mano.")
    st = sowing["decision"]["status"]
    stale = is_stale_ref(now_utc)       # pronóstico archivado: no se puede prometer "hoy"
    cs = crop["short"].lower()
    if stale:
        s_es = {
            "sembrar": f"Para sembrar {cs}: con ese pronóstico se podría hacer, las próximas noches son seguras.",
            "cuidado": f"Para sembrar {cs}: con ese pronóstico se podría sembrar, pero cuiden la noche más fría.",
            "esperar": f"Para sembrar {cs}: con ese pronóstico convendría esperar unos días, la helada dañaría los brotes.",
            "fuera_campana": f"Para {cs}: no es época habitual de siembra.",
        }[st]
    else:
        s_es = {
            "sembrar": f"Para sembrar {cs}: pueden hacerlo hoy, las próximas noches son seguras.",
            "cuidado": f"Para sembrar {cs}: pueden sembrar, pero cuiden la noche más fría.",
            "esperar": f"Para sembrar {cs}: esperen unos días, la helada dañaría los brotes.",
            "fuera_campana": f"Para {cs}: no es época habitual de siembra.",
        }[st]
    fum_es, fum_qu = _fum_phrase(lab)
    c_es = ""
    # Solo con 3 o más avisos y si son de varios teléfonos (o de ejemplo): un aviso suelto o los de un solo teléfono no se difunden por radio.
    if community["total"] >= MIN_COMMUNITY_REPORTS and (community.get("shared", True) or community.get("demo")):
        pre = "En esta demostración, avisos de ejemplo: " if community.get("demo") else "Avisos de vecinos, sin verificar: "
        c_es = f"{pre}{community['helo']} de {community['total']} dicen que helaron sus chacras."
    cierre_es = "Si helaron sus chacras, avisen por la aplicación. Cuídense mucho. Aquí AllpaVoz tres ka."
    aviso_viejo = f"Atención: este boletín usa el pronóstico del {fecha}, no el de hoy."
    saludo = (f"Aquí AllpaVoz tres ka, el boletín para {district_name}. {aviso_viejo}"
              if stale else f"Aquí AllpaVoz tres ka, el boletín para {district_name}. Hoy {fecha}.")
    es_sent = [saludo, f_es, a_es, s_es, fum_es]
    if c_es:
        es_sent.append(c_es)
    es_sent.append(cierre_es)

    # --- quechua ancashino (referencial)
    if sev == 0:
        f_qu = f"Kunan tuta {district_name}pi mana qasa kanqachu."
    elif sev == 1:
        f_qu = f"Kunan tuta {district_name}pi chiri kanqa; qasa kanman."
    elif kind == "negra":
        f_qu = (f"Kunan tuta {district_name}pi yana qasa kanqa, mana yuraqchu rikakunqa. "
                f"Tuta 1 urapita 6 urakama {qu_t(tmin)} graduman urmanqa.")
    else:
        f_qu = (f"Kunan tuta {district_name}pi yuraq qasa kanqa. "
                f"Tuta 1 urapita 6 urakama {qu_t(tmin)} graduman urmanqa.")
    a_qu = ("Kunan tardi chakrakunata ichuwan tapaychik." if sev >= 2
            else "Kunan tuta mana tapana kanchu." if sev == 0 else "Ichuta hapiypa churaychik.")
    s_qu = {
        "sembrar": f"{crop['short']} tarpuychik, kunan mana qasa kanqachu.",
        "cuidado": f"{crop['short']} tarpuytaqa atinkichik, ichik cuidaychik.",
        "esperar": "Qasa kaptin ama tarpuychikchu; mana qasa kaptin tarpuychik.",
        "fuera_campana": "Kunan tarpuy pachaqa manam kanchu.",
    }[st]
    qu_sent = [f"AllpaVoz 3K willakuy, {district_name}paq."] + ([aviso_viejo] if stale else []) + [
        f_qu, a_qu, s_qu, fum_qu, "AllpaVozta willawaychik chakraykipi qasa kaptin. Yusulpaykichik."]
    text_es, text_qu = " ".join(es_sent), " ".join(qu_sent)
    words = len(text_es.split())
    wa_viejo = f"_Es el pronóstico del {fecha}, no el de hoy._\n\n" if stale else ""
    wa = (f"*AllpaVoz 3K | {district_name} | {fecha}*\n\n{wa_viejo}{f_es}\n\n{a_es}\n{s_es}\n{fum_es}\n\n"
          f"_Versión en quechua (referencial):_\n{' '.join([f_qu, a_qu, s_qu, fum_qu])}\n\nMás en AllpaVoz 3K.")
    return {
        "title": f"Boletín de {district_name}", "date_peru": fecha, "text_es": text_es, "text_qu": text_qu,
        "sentences_es": es_sent, "sentences_qu": qu_sent, "whatsapp": wa, "words": words,
        "est_seconds": int(round(words / 2.4)),
        "qu_disclaimer": "Texto en quechua ancashino de carácter referencial: debe validarse con hablantes de la zona antes de difundirse por radio.",
    }


def qu_t(t: float) -> str:
    r = round(t * 2) / 2
    s = (f"{abs(r):.1f}").replace(".", ",").replace(",0", "")
    return ("menos " + s) if r < 0 else s


def home_voice(home_payload: dict, district_name: str) -> dict:
    n = home_payload["tonight"]
    sev, kind, tmin = n["sev"], n["frost_type"], n["tmin_c"]
    if sev == 0:
        es = f"En {district_name}, esta noche no se espera helada. La mínima será de {say_t(tmin)}."
    elif sev == 1:
        es = f"En {district_name}, esta noche estará fría, cerca de congelar. Tengan paja a la mano."
    else:
        tipo = "negra" if kind == "negra" else "blanca"
        extra = " No dejará escarcha, pero quema las plantas." if kind == "negra" else " Se verá escarcha sobre las hojas."
        es = (f"En {district_name}, esta madrugada se espera helada {tipo}, con una mínima de {say_t(tmin)}.{extra} "
              "Cubran sus cultivos antes de las 5 de la tarde.")
    best = home_payload["labores"]["fumigation"].get("best")
    if best:
        es += f" Para fumigar, {best['day'].lower()} {_say_range(int(best['start_peru'][:2]), int(best['end_peru'][:2]))}."
    return {"es": es}


# ----------------------------------------------------------------------------- malla comparativa (Vista Jurado)
def grid_fields(bundle: ForecastBundle, hour_idx: int) -> dict:
    ia, gf = bundle.ia[hour_idx], bundle.gfs_on_wrf[hour_idx]
    gnat = bundle.gfs[hour_idx]

    def pack(a):
        return {"t": np.round(a[..., 1] - 273.15, 2).flatten().tolist(), "rh": np.round(a[..., 0], 1).flatten().tolist(),
                "u": np.round(a[..., 2], 2).flatten().tolist(), "v": np.round(a[..., 3], 2).flatten().tolist()}

    dT = (ia[..., 1] - gf[..., 1])
    stats = {
        "t_rmse_c": round(float(np.sqrt(np.mean(dT ** 2))), 2),
        "t_min_ia_c": round(float(ia[..., 1].min() - 273.15), 1), "t_min_gfs_c": round(float(gf[..., 1].min() - 273.15), 1),
        "t_max_ia_c": round(float(ia[..., 1].max() - 273.15), 1), "t_max_gfs_c": round(float(gf[..., 1].max() - 273.15), 1),
        "cells_colder_2c": int((dT <= -2.0).sum()), "cells_total": int(dT.size),
        "std_detail_t_c": round(float(dT.std()), 2),
    }
    return {"ia": pack(ia), "gfs": pack(gf), "gfs_native_shape": list(gnat.shape[:2]), "stats": stats}
