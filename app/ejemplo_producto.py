"""
Hackathon IA PUCP 2026 · Ejemplo mínimo de producto, de punta a punta.

    GFS actual (Open-Meteo)  ->  tu modelo de downscaling  ->  algo útil para un usuario

Este ejemplo hace un "alerta de heladas" muy simple para las próximas 24 horas:
  1. Descarga el pronóstico GFS actual con gfs_forecast.py (grilla 17x13).
  2. Lo pasa por `predecir()`, que devuelve mapas de 3 km (70x35) de RH, T, U, V.
  3. Marca las zonas donde la temperatura baja de 0 °C y guarda un mapa en salidas/.

IMPORTANTE: `predecir()` trae un MODELO DE RELLENO (interpolación + corrección por
altura), solo para que el ejemplo corra. NO es un modelo válido para la hackathon.
Reemplázalo por TU modelo de Kaggle, con los mismos pesos de tu submission final.

Uso:
    pip install -r requirements.txt
    python app/ejemplo_producto.py
    python app/ejemplo_producto.py --desde 2026-07-01 --hasta 2026-07-02   # fechas pasadas

Por defecto lee data/static.npz (se baja de la competencia en Kaggle, pestaña Data)
y guarda el mapa en app/salidas/.
"""
import argparse
import os
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np

from gfs_forecast import LATS as GFS_LATS, LONS as GFS_LONS, get_gfs_forecast, make_windows

VARS = ["RH", "T", "U", "V"]
APP = Path(__file__).resolve().parent          # carpeta app/
RAIZ = APP.parent                                # raíz del repositorio


# ---------------------------------------------------------------------------
# 1. TU MODELO VA AQUÍ
# ---------------------------------------------------------------------------
def _unpack_fno(ck):
    st = ck["estado"]
    if not ck.get("fp16"):
        return st
    out = {}
    for k, v in st.items():
        if v.ndim > 0 and v.shape[-1] == 2 and ("spec.w1" in k or "spec.w2" in k):
            import torch
            out[k] = torch.view_as_complex(v.float().contiguous())
        elif hasattr(v, "is_floating_point") and v.is_floating_point():
            out[k] = v.float()
        else:
            out[k] = v
    return out


def predecir(Xw, static, times=None):
    """
    Entrada:
      Xw     : (N, 3, 17, 13, 4) ventanas [t-2, t-1, t] del GFS, en unidades físicas
               (RH %, T K, U m/s, V m/s). Fila 0 = norte.
      static : contenido de static.npz (dem, wrf_lats, wrf_lons, ...)
      times  : opcional, secuencia de timestamps 'YYYYMMDDHH' UTC.
    Salida:
      Y      : (N, 70, 35, 4) mapas a 3 km, mismas unidades. FILA 0 = SUR (como en Kaggle).
    """
    import glob, sys
    import torch

    train_dir = str(RAIZ / "train")
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)

    from cnn_inferencia import cargar_cnn, construir, ordenar_checkpoints, constantes_comunes
    from phys_atten_3km import PhysAttenNet, build_static_tensors as build_st_phys
    from synoptic_film_3km import SynopticFiLMNet, build_static_tensors as build_st_syn
    from spectral_fno_3km import SpectralSynopticNet, build_static_tensors as build_st_fno

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models_dir = RAIZ / "models"
    hs = np.array([int(str(t)[-2:]) for t in times], dtype=np.int64) if times is not None else np.zeros(len(Xw), dtype=np.int64)

    with torch.no_grad():
        xb_raw = torch.as_tensor(Xw, dtype=torch.float32, device=dev)
        hb = torch.as_tensor(hs, dtype=torch.long, device=dev)

        # 1. Ensamble 12-CNN
        rutas_cnn = sorted(glob.glob(str(models_dir / "ensamble" / "*.pt")))
        cks = [cargar_cnn(r) for r in rutas_cnn]
        _, cks = ordenar_checkpoints(rutas_cnn, cks)
        lo_cnn, hi_cnn = constantes_comunes(cks, rutas_cnn)
        p_cnn = []
        for c in cks:
            net = construir(c).to(dev)
            xn = (xb_raw - c["mu_x"].to(dev)) / c["sd_x"].to(dev).clamp_min(1e-6)
            p_cnn.append((net(xn, hb) * c["asd"].to(dev) + c["clim"].to(dev)[hb]).cpu().numpy())
        P_cnn12 = np.mean(p_cnn, axis=0)

        # 2. PhysAttenNet (3 semillas)
        g, t, s = build_st_phys(static)
        p_phys = []
        for r in sorted(glob.glob(str(models_dir / "physatten_final_s*.pt"))):
            ck = torch.load(r, map_location=dev, weights_only=True)
            net = PhysAttenNet(g, t, s, width=ck["width"], drop=0.0).to(dev)
            net.load_state_dict(ck["estado"]); net.eval()
            p_phys.append(net(xb_raw, hb).cpu().numpy())
        P_phys = np.mean(p_phys, axis=0)

        # 3. SynopticFiLMNet (3 semillas)
        g, t, s = build_st_syn(static)
        p_syn = []
        for r in sorted(glob.glob(str(models_dir / "synfilm_final_s*.pt"))):
            ck = torch.load(r, map_location=dev, weights_only=True)
            net = SynopticFiLMNet(g, t, s, width=ck["width"], syn_dim=ck["syn_dim"], drop=0.0).to(dev)
            net.load_state_dict(ck["estado"]); net.eval()
            p_syn.append(net(xb_raw, hb).cpu().numpy())
        P_syn = np.mean(p_syn, axis=0)

        # 4. SpectralFNO-FiLMNet (5 semillas)
        g, t, s = build_st_fno(static)
        p_fno = []
        for r in sorted(glob.glob(str(models_dir / "fno_final_s*.pt"))):
            ck = torch.load(r, map_location=dev, weights_only=True)
            net = SpectralSynopticNet(g, t, s, width=ck["width"], syn_dim=ck["syn_dim"], drop=0.0).to(dev)
            net.load_state_dict(_unpack_fno(ck)); net.eval()
            p_fno.append(net(xb_raw, hb).cpu().numpy())
        P_fno = np.mean(p_fno, axis=0)

    w_cnn  = np.array([0.26, 0.22, 0.20, 0.22], dtype=np.float32).reshape(1, 1, 1, 4)
    w_phys = np.array([0.18, 0.28, 0.28, 0.26], dtype=np.float32).reshape(1, 1, 1, 4)
    w_syn  = np.array([0.24, 0.24, 0.20, 0.26], dtype=np.float32).reshape(1, 1, 1, 4)
    w_fno  = np.array([0.32, 0.26, 0.32, 0.26], dtype=np.float32).reshape(1, 1, 1, 4)
    P_blend = w_cnn * P_cnn12 + w_phys * P_phys + w_syn * P_syn + w_fno * P_fno
    return np.clip(P_blend, lo_cnn, hi_cnn).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. LO QUE EL PRODUCTO HACE CON LA SALIDA DEL MODELO
# ---------------------------------------------------------------------------
def alerta_heladas(Y, times, umbral_c=0.0):
    """Para cada píxel: ¿habrá helada en el periodo? y la hora (Lima) de la mínima."""
    T_c = Y[..., 1] - 273.15                               # (N, 70, 35)
    tmin = T_c.min(axis=0)
    hora_min = np.asarray(times)[T_c.argmin(axis=0)]
    helada = tmin < umbral_c
    return tmin, hora_min, helada


def a_hora_lima(t_utc):
    return (datetime.strptime(str(t_utc), "%Y%m%d%H") - timedelta(hours=5)).strftime("%a %d/%m %H:00")


def guardar_mapa(tmin, helada, static, titulo, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lats, lons = static["wrf_lats"], static["wrf_lons"]
    ext = [lons.min(), lons.max(), lats.min(), lats.max()]
    fig, ax = plt.subplots(1, 2, figsize=(9, 8), constrained_layout=True)
    im = ax[0].imshow(tmin, origin="lower", extent=ext, cmap="coolwarm")   # origin=lower: fila 0 = sur
    ax[0].set_title("Temperatura mínima (°C)")
    fig.colorbar(im, ax=ax[0], shrink=0.7)
    ax[1].imshow(static["dem"], origin="lower", extent=ext, cmap="gray")
    ax[1].contourf(np.linspace(ext[0], ext[1], tmin.shape[1]), np.linspace(ext[2], ext[3], tmin.shape[0]),
                   helada.astype(float), levels=[0.5, 1.5], colors=["#4aa3ff"], alpha=0.6)
    ax[1].set_title("Zonas con helada (azul) sobre el relieve")
    for a in ax:
        a.set_xlabel("Longitud"); a.set_ylabel("Latitud")
    fig.suptitle(titulo)
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _interpolar_a_wrf(Xt, wrf_lats, wrf_lons):
    """Bilineal por coordenadas: (N, 17, 13, 4) GFS -> (N, 70, 35, 4) WRF (fila 0 = sur)."""
    lat_g = GFS_LATS[::-1]                     # pasar a sur -> norte (creciente)
    Xs = Xt[:, ::-1]
    fi = np.interp(wrf_lats, lat_g, np.arange(len(lat_g)))
    fj = np.interp(wrf_lons, GFS_LONS, np.arange(len(GFS_LONS)))
    i0 = np.clip(np.floor(fi).astype(int), 0, len(lat_g) - 2); di = (fi - i0)[None, :, None, None]
    j0 = np.clip(np.floor(fj).astype(int), 0, len(GFS_LONS) - 2); dj = (fj - j0)[None, None, :, None]
    A = Xs[:, i0][:, :, j0]; B = Xs[:, i0][:, :, j0 + 1]
    C = Xs[:, i0 + 1][:, :, j0]; D = Xs[:, i0 + 1][:, :, j0 + 1]
    return ((A * (1 - dj) + B * dj) * (1 - di) + (C * (1 - dj) + D * dj) * di).astype(np.float32)


def _suavizar(a, k=9):
    p = k // 2
    ap = np.pad(a, p, mode="edge")
    out = np.zeros_like(a, dtype=np.float32)
    for di in range(k):
        for dj in range(k):
            out += ap[di:di + a.shape[0], dj:dj + a.shape[1]]
    return out / (k * k)


def main():
    ap = argparse.ArgumentParser(description="Ejemplo de producto: alerta de heladas")
    ap.add_argument("--static", default=str(RAIZ / "data" / "static.npz"), help="ruta a static.npz (de Kaggle)")
    ap.add_argument("--horas", type=int, default=24, help="horas de pronóstico hacia adelante")
    ap.add_argument("--desde", help="fecha pasada YYYY-MM-DD (opcional)")
    ap.add_argument("--hasta", help="fecha pasada YYYY-MM-DD (opcional)")
    a = ap.parse_args()

    if not os.path.exists(a.static):
        raise SystemExit(f"No encuentro {a.static}. Baja la data de Kaggle a la carpeta data/ (ver README).")
    static = dict(np.load(a.static))
    if a.desde:
        X, times = get_gfs_forecast(start_date=a.desde, end_date=a.hasta or a.desde)
    else:
        X, times = get_gfs_forecast(forecast_hours=a.horas, cache_path=str(APP / "gfs_cache.npz"))
    Xw, times = make_windows(X, times)
    Y = predecir(Xw, static, times=times)
    assert Y.shape[1:] == (70, 35, 4), f"predecir() debe devolver (N, 70, 35, 4), devolvió {Y.shape}"

    tmin, hora_min, helada = alerta_heladas(Y, times)
    os.makedirs(APP / "salidas", exist_ok=True)
    ruta = str(APP / "salidas" / "alerta_heladas.png")
    periodo = f"{a_hora_lima(times[0])} a {a_hora_lima(times[-1])} (hora de Lima)"
    guardar_mapa(tmin, helada, static, f"Alerta de heladas · {periodo}", ruta)

    print(f"Periodo: {periodo}")
    print(f"Temperatura mínima en el dominio: {tmin.min():.1f} °C")
    print(f"Zonas con helada: {100 * helada.mean():.0f}% del territorio")
    if helada.any():
        i, j = np.unravel_index(tmin.argmin(), tmin.shape)
        print(f"Punto más frío: lat {static['wrf_lats'][i]:.2f}, lon {static['wrf_lons'][j]:.2f}, "
              f"{static['dem'][i, j]:.0f} m, {tmin[i, j]:.1f} °C el {a_hora_lima(hora_min[i, j])}")
    print("Mapa guardado en", ruta)


if __name__ == "__main__":
    main()
