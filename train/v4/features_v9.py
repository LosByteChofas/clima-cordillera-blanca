"""Phase v9: Multi-Day Diurnal-Cloudiness & Exact WRF PDE Advection Physics on top of v8_cross.

Zero-seasonal-drift additions verified by residual error mining on dev & hold:
1) Coarse 17x13 (+12 ch):
   - X_diurnal12 = X(t) - 0.5*(X(t-12h) + X(t+12h)): 12h diurnal cycle / cloudiness amplitude
     (mined +0.17..+0.22 residual correlation on BOTH dev & hold).
   - X_tend24_back = X(t) - X(t-24h) and X_tend24_fwd = X(t+24h) - X(t): synoptic front velocity.
2) Fine 70x35 (+14 ch):
   - Xi - Xi_day (4 ch): exact intra-day diurnal anomaly (zero seasonal shift).
   - Fine 12h diurnal amplitude for RH, T (2 ch) + full-day diurnal range max-min for RH, T (2 ch).
   - Clear-sky radiative interactions (2 ch): day_amp_T * cos_inc (slope heating) & day_amp_T * SVF (valley cooling).
   - Exact WRF PDE nonlinear horizontal advection terms -(u*d/dx + v*d/dy) for (RH, T, U, V) (4 ch).
"""
import numpy as np

from train.v4.common import build_temporal_indices, interp_gfs_to_wrf
from train.v4.features_v8 import assemble_features_v8, build_static_features_v8


def _compute_gfs_pde_advection(X_raw, st):
    """Compute exact horizontal PDE advection -(u*df/dx + v*df/dy) on GFS grid then interp to 70x35."""
    # GFS grid spacing in meters (approx 27 km)
    lats = st['gfs_lats'].astype(np.float64)
    lons = st['gfs_lons'].astype(np.float64)
    dy = float(np.mean(np.abs(np.diff(lats)))) * 111320.0
    dx = float(np.mean(np.abs(np.diff(lons)))) * 111320.0 * np.cos(np.deg2rad(float(np.mean(lats))))
    lat_sign = 1.0 if lats[-1] > lats[0] else -1.0
    lon_sign = 1.0 if lons[-1] > lons[0] else -1.0

    # X_raw: (N, 17, 13, 4) -> [RH, T, U, V]
    u = X_raw[..., 2].astype(np.float32)
    v = X_raw[..., 3].astype(np.float32)
    adv_coarse = np.empty_like(X_raw, dtype=np.float32)
    for k in range(4):
        f = X_raw[..., k].astype(np.float32)
        df_dy = np.gradient(f, axis=1) * (lat_sign / dy)
        df_dx = np.gradient(f, axis=2) * (lon_sign / dx)
        # Scale to per-hour units (* 3600s) for clean numerical scale
        adv_coarse[..., k] = -(u * df_dx + v * df_dy) * 3600.0
    return interp_gfs_to_wrf(adv_coarse, st, order=1).astype(np.float32)


def assemble_features_v9(
    X_raw,
    times,
    static_info,
    st,
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    limite=None,
    causal_mode=False,
    compact_feats=True,
):
    """Assemble v9 features = v8_cross + diurnal cloudiness/±12h/±24h + WRF PDE advection."""
    base = assemble_features_v8(
        X_raw, times, static_info, st,
        offsets=offsets, limite=limite, causal_mode=causal_mode,
        compact_feats=compact_feats, intra_day=False,
    )
    N = len(X_raw)
    Xi = base['Xi']
    Xi_day = base['Xi_day']
    day_idx = base['day_idx']
    day_mask = base['day_mask']

    # Exact timestamp-aware multi-day lags (-24, -12, +12, +24) respecting gaps & split boundary
    long_offs = (-24, -12, 12, 24)
    ti_long = build_temporal_indices(times, offsets=long_offs, limite=limite)
    widx = ti_long['win_idx']  # (N, 4)

    X_m24 = X_raw[widx[:, 0]].transpose(0, 3, 1, 2)
    X_m12 = X_raw[widx[:, 1]].transpose(0, 3, 1, 2)
    X_p12 = X_raw[widx[:, 2]].transpose(0, 3, 1, 2)
    X_p24 = X_raw[widx[:, 3]].transpose(0, 3, 1, 2)
    X_0 = X_raw.transpose(0, 3, 1, 2)

    if causal_mode:
        X_diur12 = X_0 - X_m12
        X_t24_b = X_0 - X_m24
        X_t24_f = np.zeros_like(X_0, dtype=np.float32)
    else:
        X_diur12 = X_0 - 0.5 * (X_m12 + X_p12)
        X_t24_b = X_0 - X_m24
        X_t24_f = X_p24 - X_0

    coarse_v9 = np.concatenate([
        base['coarse'],
        X_diur12.astype(np.float32),
        X_t24_b.astype(np.float32),
        X_t24_f.astype(np.float32),
    ], axis=1).astype(np.float32)

    # Fine diurnal anomaly Xi - Xi_day (4 ch)
    xi_anom = (Xi - Xi_day).astype(np.float32)

    # Fine 12h diurnal amplitude for RH, T (2 ch)
    Xi_m12 = Xi[widx[:, 1], :, :, :2]
    Xi_p12 = Xi[widx[:, 2], :, :, :2]
    if causal_mode:
        xi_diur12_rt = (Xi[..., :2] - Xi_m12).astype(np.float32)
    else:
        xi_diur12_rt = (Xi[..., :2] - 0.5 * (Xi_m12 + Xi_p12)).astype(np.float32)

    # Day diurnal range (max - min over valid day hours) for RH and T (2 ch) — clear-sky detector!
    day_amp_rt = np.zeros((N, 70, 35, 2), dtype=np.float32)
    for n in range(N):
        valid = day_mask[n] > 0.5
        if valid.sum() >= 2:
            sub = Xi[day_idx[n, valid], :, :, :2]  # (K, 70, 35, 2)
            day_amp_rt[n] = sub.max(axis=0) - sub.min(axis=0)

    # Clear-sky topographic radiative interactions (2 ch):
    # _solar_topographic_features returns 4 channels: [cos_z_pos, cos_z, dcos_dt, topo_insol] -> topo_insol is -1!
    topo_insol = base['fine_dyn'][:, -1, :, :]  # (N, 70, 35)
    svf = static_info['svf'][None, :, :].astype(np.float32)  # (1, 70, 35)
    amp_t = day_amp_rt[..., 1]  # (N, 70, 35)
    clear_slope_heat = (amp_t * topo_insol).astype(np.float32)
    clear_valley_cool = (amp_t * svf).astype(np.float32)

    # Exact WRF PDE horizontal advection -(u*df/dx + v*df/dy) (4 ch)
    pde_adv = _compute_gfs_pde_advection(X_raw, st)

    extra_fine = np.concatenate([
        xi_anom,                         # 4 ch
        xi_diur12_rt,                    # 2 ch
        day_amp_rt,                      # 2 ch
        clear_slope_heat[..., None],     # 1 ch
        clear_valley_cool[..., None],    # 1 ch
        pde_adv,                         # 4 ch
    ], axis=-1).transpose(0, 3, 1, 2).astype(np.float32)

    fine_v9 = np.concatenate([base['fine_dyn'], extra_fine], axis=1).astype(np.float32)

    out = dict(base)
    out['coarse'] = coarse_v9
    out['fine_dyn'] = fine_v9
    return out
