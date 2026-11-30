"""Motor de inferencia oficial de ChacraClima 3K (Ensamble v5_v3 · Score Kaggle 0.51879).

Ejecuta exactamente los mismos 54 checkpoints de `submission_v5_v3.csv`
(29 modelos en models/v4/ + 24 CNN en models/ensamble/ + 1 U-Net en models/modelo_v3.pt
combinados con models/blend_config_v5.json) alimentados con pronóstico GFS en vivo
desde Open-Meteo, sin requerir `data/train.npz` ni `data/static.npz`.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

APP_DIR = Path(__file__).resolve().parent
RAIZ = APP_DIR.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from app.gfs_forecast import get_gfs_forecast  # noqa: E402
from train.cnn_inferencia import (  # noqa: E402
    cargar_cnn,
    ordenar_checkpoints,
    predecir as predecir_cnn,
)
from train.modelo_v3 import cargar_modelo, predecir_desde_gfs  # noqa: E402
from train.v4.common import (  # noqa: E402
    VARS,
    build_static_features,
    interp_gfs_to_wrf,
)
from train.v4.generate_submission_v4 import predict_checkpoint  # noqa: E402
from train.v4.optimize_blend import apply_var_weights  # noqa: E402

MODEL_TAG = "v5_v3_kaggle_0.51879"
LIMA_OFFSET = timedelta(hours=-5)

# Zonas agrícolas reales dentro del dominio 70x35 (Callejón de Huaylas y Conchucos)
AGRICULTURAL_ZONES = [
    {"id": "huaraz", "name": "Huaraz (Valle)", "province": "Huaraz", "crops": "Papa, maíz amiláceo, hortalizas", "lat": -9.527, "lon": -77.528},
    {"id": "carhuaz", "name": "Carhuaz (Chacras)", "province": "Carhuaz", "crops": "Papa, maíz choclo, habas", "lat": -9.282, "lon": -77.645},
    {"id": "yungay", "name": "Yungay (Mancos)", "province": "Yungay", "crops": "Maíz, frutales, flores", "lat": -9.139, "lon": -77.745},
    {"id": "caraz", "name": "Caraz (Huaylas)", "province": "Huaylas", "crops": "Palto, durazno, maíz, fresas", "lat": -9.047, "lon": -77.810},
    {"id": "marcara", "name": "Marcará / Vicos", "province": "Carhuaz", "crops": "Papa nativa, cebada, oca", "lat": -9.318, "lon": -77.568},
    {"id": "recuay", "name": "Recuay (Valle Alto)", "province": "Recuay", "crops": "Papa, pastos, avena forrajera", "lat": -9.721, "lon": -77.456},
    {"id": "olleros", "name": "Olleros (Altura)", "province": "Huaraz", "crops": "Papa nativa, quinua, tarwi", "lat": -9.670, "lon": -77.458},
    {"id": "catac", "name": "Cátac (Puna Agro)", "province": "Recuay", "crops": "Pastos altoandinos, papa amarga", "lat": -9.804, "lon": -77.432},
    {"id": "chavin", "name": "Chavín de Huántar", "province": "Huari", "crops": "Papa, maíz, trigo, habas", "lat": -9.586, "lon": -77.177},
    {"id": "san_marcos", "name": "San Marcos (Mosna)", "province": "Huari", "crops": "Maíz, frutales de quebrada, papa", "lat": -9.524, "lon": -77.157},
    {"id": "huari", "name": "Huari (Conchucos)", "province": "Huari", "crops": "Papa, trigo, quinua, arveja", "lat": -9.348, "lon": -77.174},
]

QUECHUA_TEXTS = {
    "es": {
        "brand_sub": "Microclima Agrícola · Cordillera Blanca",
        "frost_title": "Riesgo de Helada",
        "spray_title": "Ventana de Fumigación",
        "irrigation_title": "Riego y Estrés Hídrico",
        "frost_red": "ALERTA ROJA: Helada severa prevista. Aplica riego nocturno anti-helada y cubre almácigos antes del atardecer.",
        "frost_amber": "PRECAUCIÓN: Enfriamiento cercano a helada radiativa en calma. Vigila quebradas bajas entre 02:00 y 06:00.",
        "frost_green": "SIN HELADA: Temperatura segura para cultivos en las próximas 48 horas.",
        "spray_good": "ÓPTIMA: Viento suave y humedad estable. Aprovecha esta franja sin deriva.",
        "spray_warn": "RESTRINGIDA: Viento moderado o humedad baja; fumiga solo en horas señaladas.",
        "spray_bad": "NO FUMIGAR: Viento fuerte o inversión nocturna; alto riesgo de deriva y pérdida.",
        "irr_high": "RIEGO NECESARIO: Demanda hídrica elevada (VPD alto). Programa riego temprano o por goteo.",
        "irr_anti": "RIEGO ANTI-HELADA: Suelo húmedo retiene calor nocturno y atenúa la caída térmica.",
        "irr_ok": "HUMEDAD ESTABLE: Sin estrés hídrico severo en las próximas 48 horas.",
    },
    "qu": {
        "brand_sub": "Allpa Pacha Qawana · Yuraq Urqu",
        "frost_title": "Qasa Chayamunan",
        "spray_title": "Hampi Chaqchuy Pacha",
        "irrigation_title": "Yaku Qarpay / Chakiy",
        "frost_red": "CHAYAMUNMI QASA: Sinchi alalaymi kanqa. Paqaspa yakuwan qarpay hinaspa murukunata qatay.",
        "frost_amber": "QAWAKUY: Qasaqa ichapas chayamunman 02:00–06:00 tutamanta. Wayra mana kaptinqa qatay.",
        "frost_green": "MANAM QASA KANCHU: Allin qoniymi kawsaykunapaq kay 48 horaskama.",
        "spray_good": "ALLINMI HAMPIYPAQ: Wayraqa llampullam, manam hampita apanqachu.",
        "spray_warn": "ALLILLANMANTA: Wayraqa ichaqa purinmi; akllasqa horallapi hampiy.",
        "spray_bad": "AMA HAMPIYCHU: Sinchi wayram kan; hampiykitaqa qasillanmanmi apakunqa.",
        "irr_high": "YAKU MUNANMI: Pachaqa chakichkanmi. Tutamanta utaq chisi qarpay.",
        "irr_anti": "QASAPAQ QARPAY: Hoqo allpaqa qoniytam waqaychan qasa mana rupananpaq.",
        "irr_ok": "ALLIN HOQOYUQ: Kawsaykunaqa manam sinchi yaku muchuypichu.",
    },
}


def resolve_static_path() -> Path:
    """Devuelve static_ref.npz incluido en models/ o fallback a data/static.npz."""
    candidates = [
        RAIZ / "models" / "static_ref.npz",
        RAIZ / "data" / "static.npz",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("No se encontró models/static_ref.npz ni data/static.npz.")


def resolve_blend_path() -> Path:
    """Devuelve blend_config_v5.json desde models/ o train/v4/."""
    candidates = [
        RAIZ / "models" / "blend_config_v5.json",
        RAIZ / "train" / "v4" / "blend_config_v5.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("No se encontró blend_config_v5.json.")


def load_static_dict() -> dict[str, np.ndarray]:
    with np.load(resolve_static_path()) as d:
        return {k: d[k] for k in d.files}


def _find_nearest_pixel(lat: float, lon: float, static: dict[str, np.ndarray]) -> tuple[int, int]:
    r = int(np.argmin(np.abs(static["wrf_lats"] - lat)))
    c = int(np.argmin(np.abs(static["wrf_lons"] - lon)))
    return r, c


def get_zones_with_grid(static: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    zones = []
    for z in AGRICULTURAL_ZONES:
        r, c = _find_nearest_pixel(z["lat"], z["lon"], static)
        zones.append({
            **z,
            "row": r,
            "col": c,
            "grid_lat": float(static["wrf_lats"][r]),
            "grid_lon": float(static["wrf_lons"][c]),
            "elevation_m": int(round(float(static["dem"][r, c]))),
        })
    return zones


def utc_to_lima_str(t_utc: str, fmt: str = "%d/%m %H:00") -> str:
    dt_utc = datetime.strptime(str(t_utc), "%Y%m%d%H")
    return (dt_utc + LIMA_OFFSET).strftime(fmt)


def utc_to_lima_iso(t_utc: str) -> str:
    dt_utc = datetime.strptime(str(t_utc), "%Y%m%d%H")
    return (dt_utc + LIMA_OFFSET).strftime("%Y-%m-%dT%H:00-05:00")


def _compute_dew_and_vpd(rh: np.ndarray, temp_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Calcula punto de rocío (°C) y déficit de presión de vapor VPD (kPa)."""
    es = 0.6108 * np.exp((17.27 * temp_c) / np.maximum(temp_c + 237.3, 40.0))  # kPa
    rh_c = np.clip(rh, 1.0, 100.0)
    ea = es * (rh_c / 100.0)
    vpd = np.maximum(es - ea, 0.0)
    gamma = np.log(rh_c / 100.0) + (17.27 * temp_c) / np.maximum(temp_c + 237.3, 40.0)
    dew = (237.3 * gamma) / np.maximum(17.27 - gamma, 0.5)
    return dew.astype(np.float32), vpd.astype(np.float32)


def _wind_cardinal(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"]
    return dirs[int((deg + 22.5) // 45) % 8]


def _predict_v5_v3_raw(
    X_raw: np.ndarray,
    times: np.ndarray,
    static: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, str]:
    """Ejecuta exactamente el ensamble de 54 checkpoints de submission_v5_v3."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    sfeat = build_static_features(static)
    with open(resolve_blend_path(), "r", encoding="utf-8") as f:
        bcfg = json.load(f)

    fams = bcfg["families"]
    fams_00 = bcfg["families_00"]
    W_rest = np.array(bcfg["W_rest_joint"], dtype=np.float64)
    W_00 = np.array(bcfg["W_00_joint"], dtype=np.float64)

    models_v4_dir = RAIZ / "models" / "v4"
    ens_dir = RAIZ / "models" / "ensamble"
    v3_path = RAIZ / "models" / "modelo_v3.pt"

    feat_cache: dict[tuple, dict] = {}
    fam_preds: dict[str, np.ndarray] = {}
    lo_clip = hi_clip = None

    for fam in fams:
        if fam == "ctrl_w128":
            ens_paths = sorted(glob.glob(str(ens_dir / "net_*.pt")))
            if not ens_paths:
                raise FileNotFoundError(f"Faltan checkpoints en {ens_dir}")
            cks = [cargar_cnn(p) for p in ens_paths]
            ens_paths, cks = ordenar_checkpoints(ens_paths, cks)
            suma = None
            for c in cks:
                pr_c = predecir_cnn(c, X_raw, times, recortar=False)
                suma = pr_c.astype(np.float64) if suma is None else suma + pr_c.astype(np.float64)
            fam_preds[fam] = suma / len(cks)
            if v3_path.exists():
                P_v3 = predecir_desde_gfs(cargar_modelo(str(v3_path)), X_raw, times, static).astype(np.float64)
                fam_preds[fam] = 0.85 * fam_preds[fam] + 0.15 * P_v3
            continue

        paths = sorted(glob.glob(str(models_v4_dir / f"{fam}_full_s*.pt")))
        if not paths:
            raise FileNotFoundError(f"Faltan checkpoints {fam}_full_s*.pt en {models_v4_dir}")
        arrs = []
        for p in paths:
            pr, lo, hi = predict_checkpoint(p, X_raw, times, sfeat, static, feat_cache, device)
            arrs.append(pr)
            lo_clip, hi_clip = lo, hi
        fam_preds[fam] = np.mean(arrs, axis=0).astype(np.float64)

    P_global = apply_var_weights(fam_preds, fams, W_rest)
    h_te = np.array([int(str(t)[-2:]) for t in times])
    m00 = h_te == 0

    P = P_global.copy()
    if m00.any():
        preds_00 = {f: fam_preds[f][m00] for f in fams}
        for f0 in fams_00:
            if f0 in fams:
                continue
            paths00 = sorted(glob.glob(str(models_v4_dir / f"{f0}_full_s*.pt")))
            if not paths00:
                raise FileNotFoundError(f"Faltan checkpoints {f0}_full_s*.pt en {models_v4_dir}")
            arrs00 = [predict_checkpoint(p, X_raw, times, sfeat, static, feat_cache, device)[0] for p in paths00]
            preds_00[f0] = np.mean(arrs00, axis=0).astype(np.float64)
        P[m00] = apply_var_weights(preds_00, fams_00, W_00)

    if lo_clip is not None and hi_clip is not None:
        P = np.clip(P, lo_clip, hi_clip)

    Y_ia = P.astype(np.float32)
    Y_gfs = interp_gfs_to_wrf(X_raw, static, order=1).astype(np.float32)

    if device == "cuda":
        torch.cuda.empty_cache()
    return Y_ia, Y_gfs, device


class ClimateEngine:
    """Gestiona caché GFS/IA y sirve métricas agronómicas en < 15 ms."""

    def __init__(self, target_hours: int = 48):
        self.target_hours = target_hours
        self.static = load_static_dict()
        self.zones = get_zones_with_grid(self.static)
        self.gfs_cache_path = APP_DIR / "gfs_cache.npz"
        self.pred_cache_path = APP_DIR / "forecast_cache_v5_v3.npz"
        self._mem_state: dict[str, Any] | None = None

    def ensure_forecast(self, force_refresh: bool = False) -> dict[str, Any]:
        if (
            not force_refresh
            and self._mem_state is not None
            and (time.time() - self._mem_state["loaded_at"]) < 300
        ):
            return self._mem_state

        offline_fallback = False
        try:
            cache_age = 0.0 if force_refresh else 3.0
            X_raw, times = get_gfs_forecast(
                forecast_hours=60,
                past_hours=36,
                cache_path=str(self.gfs_cache_path),
                cache_max_age_h=cache_age,
            )
        except Exception:
            if self.gfs_cache_path.exists():
                d = np.load(self.gfs_cache_path)
                X_raw, times = d["X"], d["times"]
                offline_fallback = True
            elif self.pred_cache_path.exists():
                return self._load_pred_cache(offline_fallback=True)
            else:
                raise

        times_str = [str(t) for t in times]
        sig = f"{MODEL_TAG}|{times_str[0]}|{times_str[-1]}|{len(times_str)}"

        if not force_refresh and self.pred_cache_path.exists():
            with np.load(self.pred_cache_path, allow_pickle=False) as pc:
                if str(pc["sig"]) == sig:
                    state = {
                        "sig": sig,
                        "Y_ia": pc["Y_ia"],
                        "Y_gfs": pc["Y_gfs"],
                        "times": pc["times"],
                        "device": str(pc["device"]),
                        "infer_sec": float(pc["infer_sec"]),
                        "computed_at": str(pc["computed_at"]),
                        "offline_fallback": offline_fallback,
                        "loaded_at": time.time(),
                    }
                    self._mem_state = state
                    return state

        t0 = time.time()
        Y_ia_full, Y_gfs_full, device = _predict_v5_v3_raw(X_raw, times, self.static)
        infer_sec = time.time() - t0

        # Seleccionamos las 48 h objetivo desde la hora UTC actual (con contexto pasado y futuro completo)
        now_utc_key = datetime.now(timezone.utc).strftime("%Y%m%d%H")
        start_idx = 0
        for idx, ts in enumerate(times_str):
            if ts >= now_utc_key:
                start_idx = idx
                break
        else:
            start_idx = max(0, len(times_str) - self.target_hours)

        # Garantiza >= 24h de historia para modelo_v3 y <= len - 6 si es posible
        start_idx = max(start_idx, min(24, max(0, len(times_str) - self.target_hours)))
        end_idx = min(len(times_str), start_idx + self.target_hours)
        if end_idx - start_idx < min(24, len(times_str)):
            start_idx = max(0, len(times_str) - self.target_hours)
            end_idx = len(times_str)

        Y_ia = Y_ia_full[start_idx:end_idx]
        Y_gfs = Y_gfs_full[start_idx:end_idx]
        tgt_times = np.array(times_str[start_idx:end_idx])
        computed_at = (datetime.now(timezone.utc) + LIMA_OFFSET).strftime("%Y-%m-%d %H:%M Lima")

        np.savez_compressed(
            self.pred_cache_path,
            sig=sig,
            Y_ia=Y_ia,
            Y_gfs=Y_gfs,
            times=tgt_times,
            device=device,
            infer_sec=np.float32(infer_sec),
            computed_at=computed_at,
        )

        state = {
            "sig": sig,
            "Y_ia": Y_ia,
            "Y_gfs": Y_gfs,
            "times": tgt_times,
            "device": device,
            "infer_sec": float(infer_sec),
            "computed_at": computed_at,
            "offline_fallback": offline_fallback,
            "loaded_at": time.time(),
        }
        self._mem_state = state
        return state

    def _load_pred_cache(self, offline_fallback: bool = True) -> dict[str, Any]:
        with np.load(self.pred_cache_path, allow_pickle=False) as pc:
            state = {
                "sig": str(pc["sig"]),
                "Y_ia": pc["Y_ia"],
                "Y_gfs": pc["Y_gfs"],
                "times": pc["times"],
                "device": str(pc["device"]),
                "infer_sec": float(pc["infer_sec"]),
                "computed_at": str(pc["computed_at"]),
                "offline_fallback": offline_fallback,
                "loaded_at": time.time(),
            }
            self._mem_state = state
            return state

    def analyze_point(
        self,
        row: int,
        col: int,
        lang: str = "es",
        zone_name: str | None = None,
        zone_crops: str | None = None,
    ) -> dict[str, Any]:
        state = self.ensure_forecast()
        row = int(np.clip(row, 0, 69))
        col = int(np.clip(col, 0, 34))
        lang = "qu" if lang == "qu" else "es"
        txt = QUECHUA_TEXTS[lang]

        ia = state["Y_ia"][:, row, col, :]    # (H, 4)
        gfs = state["Y_gfs"][:, row, col, :]  # (H, 4)
        times = state["times"]

        ia_rh = np.clip(ia[:, 0], 0.0, 100.0)
        ia_tc = ia[:, 1] - 273.15
        ia_u, ia_v = ia[:, 2], ia[:, 3]
        ia_ws = np.hypot(ia_u, ia_v)
        ia_wdir = (np.degrees(np.arctan2(-ia_u, -ia_v)) + 360.0) % 360.0
        ia_dew, ia_vpd = _compute_dew_and_vpd(ia_rh, ia_tc)

        gfs_rh = np.clip(gfs[:, 0], 0.0, 100.0)
        gfs_tc = gfs[:, 1] - 273.15
        gfs_ws = np.hypot(gfs[:, 2], gfs[:, 3])

        # 1) Alerta de Helada (considerando inversión nocturna con calma <= 2.5 m/s)
        tmin_idx = int(np.argmin(ia_tc))
        ia_tmin = float(ia_tc[tmin_idx])
        ia_tmin_ws = float(ia_ws[tmin_idx])
        ia_tmin_rh = float(ia_rh[tmin_idx])
        gfs_tmin = float(gfs_tc[tmin_idx])
        gfs_abs_tmin = float(gfs_tc.min())

        frost_hours_ia = int((ia_tc <= 0.5).sum())
        frost_hours_gfs = int((gfs_tc <= 0.5).sum())
        radiative_risk = bool(ia_tc[tmin_idx] <= 2.8 and ia_tmin_ws <= 2.5)

        if ia_tmin <= 0.0:
            frost_level = "red"
            frost_msg = txt["frost_red"]
        elif ia_tmin <= 2.5 or radiative_risk:
            frost_level = "amber"
            frost_msg = txt["frost_amber"]
        else:
            frost_level = "green"
            frost_msg = txt["frost_green"]

        # 2) Ventana de Fumigación (sin deriva ni evaporación rápida)
        spray_ok = (ia_ws >= 0.8) & (ia_ws <= 4.0) & (ia_rh >= 45.0) & (ia_rh <= 85.0) & (ia_tc >= 5.0) & (ia_tc <= 25.0) & (ia_vpd <= 1.8)
        # Preferimos horas diurnas (06:00 a 17:00 Lima)
        lima_hours = np.array([(datetime.strptime(str(t), "%Y%m%d%H") + LIMA_OFFSET).hour for t in times])
        spray_day = spray_ok & (lima_hours >= 6) & (lima_hours <= 17)
        spray_hours_count = int(spray_day.sum())

        best_spray_window = None
        if spray_hours_count > 0:
            idxs = np.where(spray_day)[0]
            # Buscar bloque contiguo más largo
            splits = np.split(idxs, np.where(np.diff(idxs) != 1)[0] + 1)
            best_block = max(splits, key=len)
            best_spray_window = f"{utc_to_lima_str(times[best_block[0]])} – {utc_to_lima_str(times[best_block[-1]], '%H:00')}"
            spray_level = "green" if len(best_block) >= 3 else "amber"
            spray_msg = txt["spray_good"] if spray_level == "green" else txt["spray_warn"]
        else:
            spray_level = "red"
            spray_msg = txt["spray_bad"]

        # 3) Riego y Estrés Hídrico (VPD medio/pico)
        vpd_max = float(ia_vpd.max())
        vpd_mean = float(ia_vpd.mean())
        if frost_level == "red":
            irr_level = "amber"
            irr_msg = txt["irr_anti"]
        elif vpd_max >= 1.8 or vpd_mean >= 0.95:
            irr_level = "amber"
            irr_msg = txt["irr_high"]
        else:
            irr_level = "green"
            irr_msg = txt["irr_ok"]

        elev = int(round(float(self.static["dem"][row, col])))
        lat = float(self.static["wrf_lats"][row])
        lon = float(self.static["wrf_lons"][col])
        label = zone_name or f"Punto ({lat:.3f}, {lon:.3f})"

        # Comparador 27 km vs 3 km
        delta_tmin = float(ia_tmin - gfs_abs_tmin)

        # Serie horaria compacta
        hourly = []
        for i in range(len(times)):
            hourly.append({
                "time_utc": str(times[i]),
                "time_lima": utc_to_lima_str(times[i]),
                "iso_lima": utc_to_lima_iso(times[i]),
                "ia_t": round(float(ia_tc[i]), 2),
                "ia_rh": round(float(ia_rh[i]), 1),
                "ia_ws": round(float(ia_ws[i]), 2),
                "ia_wdir": round(float(ia_wdir[i]), 0),
                "ia_cardinal": _wind_cardinal(float(ia_wdir[i])),
                "ia_dew": round(float(ia_dew[i]), 2),
                "ia_vpd": round(float(ia_vpd[i]), 2),
                "gfs_t": round(float(gfs_tc[i]), 2),
                "gfs_rh": round(float(gfs_rh[i]), 1),
                "gfs_ws": round(float(gfs_ws[i]), 2),
                "spray_ok": bool(spray_day[i]),
                "frost_risk": bool(ia_tc[i] <= 2.0),
            })

        # Mensaje listo para WhatsApp
        if lang == "qu":
            wa_text = (
                f"*ChacraClima 3K · {label} ({elev} m)*\n"
                f"• Qasa: {ia_tmin:.1f} °C ({utc_to_lima_str(times[tmin_idx])})\n"
                f"• Hampi pacha: {best_spray_window or 'Mana allinchu'}\n"
                f"• Yuyaychay: {frost_msg}\n"
                f"_IA 3 km (Los ByteChofas)_"
            )
        else:
            wa_text = (
                f"*ChacraClima 3K · {label} ({elev} m)*\n"
                f"• Mínima IA 3 km: {ia_tmin:.1f} °C el {utc_to_lima_str(times[tmin_idx])} (GFS 27 km: {gfs_abs_tmin:.1f} °C)\n"
                f"• Helada: {frost_msg}\n"
                f"• Mejor fumigación: {best_spray_window or 'Evitar próximas 48 h por viento/humedad'}\n"
                f"_Modelo v5_v3 · Los ByteChofas_"
            )

        return {
            "location": {
                "name": label,
                "row": row,
                "col": col,
                "lat": round(lat, 4),
                "lon": round(lon, 4),
                "elevation_m": elev,
                "crops": zone_crops or "Agricultura de ladera / valle andino",
            },
            "meta": {
                "model": MODEL_TAG,
                "checkpoints": 54,
                "kaggle_score": 0.51879,
                "device": state["device"],
                "infer_sec": round(state["infer_sec"], 2),
                "computed_at": state["computed_at"],
                "offline_fallback": state["offline_fallback"],
                "horizon_hours": len(times),
            },
            "current": hourly[0] if hourly else {},
            "alerts": {
                "frost": {
                    "level": frost_level,
                    "title": txt["frost_title"],
                    "message": frost_msg,
                    "tmin_ia_c": round(ia_tmin, 1),
                    "tmin_time_lima": utc_to_lima_str(times[tmin_idx]),
                    "tmin_wind_ms": round(ia_tmin_ws, 1),
                    "tmin_rh": round(ia_tmin_rh, 0),
                    "radiative_regime": radiative_risk,
                    "frost_hours_ia": frost_hours_ia,
                },
                "spraying": {
                    "level": spray_level,
                    "title": txt["spray_title"],
                    "message": spray_msg,
                    "best_window": best_spray_window,
                    "valid_hours": spray_hours_count,
                },
                "irrigation": {
                    "level": irr_level,
                    "title": txt["irrigation_title"],
                    "message": irr_msg,
                    "vpd_max_kpa": round(vpd_max, 2),
                    "vpd_mean_kpa": round(vpd_mean, 2),
                },
            },
            "comparison": {
                "gfs_tmin_c": round(gfs_abs_tmin, 1),
                "gfs_tmin_at_ia_min_c": round(gfs_tmin, 1),
                "ia_tmin_c": round(ia_tmin, 1),
                "delta_tmin_c": round(delta_tmin, 1),
                "frost_hours_gfs": frost_hours_gfs,
                "frost_hours_ia": frost_hours_ia,
                "ia_mean_wind_ms": round(float(ia_ws.mean()), 1),
                "gfs_mean_wind_ms": round(float(gfs_ws.mean()), 1),
            },
            "whatsapp_text": wa_text,
            "hourly": hourly,
        }

    def get_map_payload(self, hour_idx: int | None = None, variable: str = "tmin") -> dict[str, Any]:
        """Devuelve grillas 70x35 para mapa 3 km y comparador 27 km."""
        state = self.ensure_forecast()
        ia_all = state["Y_ia"]
        gfs_all = state["Y_gfs"]
        times = state["times"]

        if hour_idx is not None:
            hi = int(np.clip(hour_idx, 0, len(times) - 1))
            ia_t = ia_all[hi, :, :, 1] - 273.15
            gfs_t = gfs_all[hi, :, :, 1] - 273.15
            ia_rh = np.clip(ia_all[hi, :, :, 0], 0.0, 100.0)
            ia_ws = np.hypot(ia_all[hi, :, :, 2], ia_all[hi, :, :, 3])
            label_time = utc_to_lima_str(times[hi])
        else:
            ia_tc_all = ia_all[:, :, :, 1] - 273.15
            gfs_tc_all = gfs_all[:, :, :, 1] - 273.15
            ia_t = ia_tc_all.min(axis=0)
            gfs_t = gfs_tc_all.min(axis=0)
            ia_rh = np.clip(ia_all[:, :, :, 0].mean(axis=0), 0.0, 100.0)
            ia_ws = np.hypot(ia_all[:, :, :, 2], ia_all[:, :, :, 3]).max(axis=0)
            label_time = f"Mínima / pico {len(times)} h"

        if variable == "wind":
            field_ia = ia_ws
            field_gfs = np.hypot(gfs_all[:, :, :, 2], gfs_all[:, :, :, 3]).max(axis=0) if hour_idx is None else np.hypot(gfs_all[hi, :, :, 2], gfs_all[hi, :, :, 3])
            unit = "m/s"
        elif variable == "rh":
            field_ia = ia_rh
            field_gfs = np.clip(gfs_all[:, :, :, 0].mean(axis=0) if hour_idx is None else gfs_all[hi, :, :, 0], 0.0, 100.0)
            unit = "%"
        elif variable == "diff":
            field_ia = ia_t - gfs_t
            field_gfs = np.zeros_like(field_ia)
            unit = "°C (IA - GFS)"
        else:
            field_ia = ia_t
            field_gfs = gfs_t
            unit = "°C"

        # Resumen por distrito para el selector de tarjetas
        zone_summaries = []
        ia_tc_all = ia_all[:, :, :, 1] - 273.15
        gfs_tc_all = gfs_all[:, :, :, 1] - 273.15
        for z in self.zones:
            r, c = z["row"], z["col"]
            ztmin = float(ia_tc_all[:, r, c].min())
            gtmin = float(gfs_tc_all[:, r, c].min())
            zlevel = "red" if ztmin <= 0.0 else ("amber" if ztmin <= 2.5 else "green")
            zone_summaries.append({
                **z,
                "tmin_ia_c": round(ztmin, 1),
                "tmin_gfs_c": round(gtmin, 1),
                "risk": zlevel,
            })

        return {
            "shape": [70, 35],
            "lats": [round(float(x), 4) for x in self.static["wrf_lats"]],
            "lons": [round(float(x), 4) for x in self.static["wrf_lons"]],
            "dem": np.round(self.static["dem"], 0).astype(int).tolist(),
            "ia_grid": np.round(field_ia, 2).tolist(),
            "gfs_grid": np.round(field_gfs, 2).tolist(),
            "ia_tmin_grid": np.round(ia_t, 2).tolist(),
            "gfs_tmin_grid": np.round(gfs_t, 2).tolist(),
            "unit": unit,
            "variable": variable,
            "label_time": label_time,
            "frost_pct_ia": round(float((ia_t <= 0.0).mean() * 100.0), 1),
            "frost_pct_gfs": round(float((gfs_t <= 0.0).mean() * 100.0), 1),
            "zones": zone_summaries,
        }
