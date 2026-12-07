"""Physical feature engineering v6 for Andean 3 km WRF downscaling.

Adds:
- Directional orographic barriers (N, S, E, W) and standard barometric pressure.
- Exact solar geometry (cos_zenith, d(cos_z)/dt) + terrain-shaded solar insolation cos(incidence).
- Adiabatic lapse-rate temperature prior (T_gfs - 0.0065 * subgrid_dz).
- Conservative moisture variables: specific humidity q, dewpoint Td, dewpoint depression (T - Td).
- Orographic wind blocking, kinetic energy, and interpolated GFS divergence/vorticity/MFC.
- Leak-free rolling 24h and 72h synoptic context (without 00 UTC calendar discontinuities).
"""
from datetime import datetime, timedelta
import numpy as np
from scipy.ndimage import maximum_filter

from train.v4.common import (
    _magnus_e_vpd,
    build_static_features,
    build_temporal_indices,
    compute_gfs_static_context,
    interp_gfs_to_wrf,
)


def _directional_barriers(dem, radius=5):
    """Compute directional upwind/downwind barrier height (max DEM within `radius` cells - DEM)."""
    H, W = dem.shape
    # Pad edge for directional slices
    pad = np.pad(dem, radius, mode='edge')
    # Eastward (looking East, col + 1 .. col + radius)
    east = np.maximum.reduce([pad[radius:radius + H, radius + k:radius + W + k] for k in range(1, radius + 1)]) - dem
    west = np.maximum.reduce([pad[radius:radius + H, radius - k:radius + W - k] for k in range(1, radius + 1)]) - dem
    # Row 0 = South, Row H-1 = North in WRF grid
    north = np.maximum.reduce([pad[radius + k:radius + H + k, radius:radius + W] for k in range(1, radius + 1)]) - dem
    south = np.maximum.reduce([pad[radius - k:radius + H - k, radius:radius + W] for k in range(1, radius + 1)]) - dem
    return np.stack([
        np.maximum(east, 0.0),
        np.maximum(west, 0.0),
        np.maximum(north, 0.0),
        np.maximum(south, 0.0),
    ], axis=0).astype(np.float32)


def build_static_features_v6(st):
    """Build 20-channel physical 3 km terrain features + raw physical fields for dynamic physics."""
    base = build_static_features(st)
    dem = np.asarray(st['dem'], dtype=np.float64)
    from scipy.ndimage import gaussian_filter
    dem_smooth = gaussian_filter(dem, sigma=4.5, mode='nearest')
    subgrid_dz = (dem - dem_smooth).astype(np.float32)

    barriers = _directional_barriers(dem, radius=5)  # (4, 70, 35): E, W, N, S
    p_std = (1013.25 * np.exp(-dem / 8400.0)).astype(np.float32)  # hPa
    slope_mag = np.hypot(base['dz_dx'], base['dz_dy'])
    ridge_idx = (subgrid_dz / (slope_mag * 3000.0 + 50.0)).astype(np.float32)

    extra_raw = np.concatenate([
        barriers,
        p_std[None, :, :],
        ridge_idx[None, :, :],
    ], axis=0).astype(np.float32)

    mu = extra_raw.mean(axis=(1, 2), keepdims=True)
    sd = np.maximum(extra_raw.std(axis=(1, 2), keepdims=True), 1e-6)
    extra_norm = ((extra_raw - mu) / sd).astype(np.float32)

    return {
        'norm': np.concatenate([base['norm'], extra_norm], axis=0).astype(np.float32),  # (20, 70, 35)
        'dz_dx': base['dz_dx'],
        'dz_dy': base['dz_dy'],
        'grid': base['grid'],
        'subgrid_dz': subgrid_dz,
        'p_std': p_std,
        'barriers': barriers,
    }


def _solar_topographic_features(times, st, dz_dx, dz_dy):
    """Compute exact solar zenith cos/sin, tendency, and terrain-shaded cos(incidence) (N, 4, 70, 35)."""
    dts = [datetime.strptime(str(t), '%Y%m%d%H') for t in times]
    doy = np.array([dt.timetuple().tm_yday for dt in dts], dtype=np.float64)
    utc_h = np.array([dt.hour for dt in dts], dtype=np.float64)

    # Solar declination (radians)
    gamma = 2.0 * np.pi * (doy - 1.0 + (utc_h - 12.0) / 24.0) / 365.0
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma) + 0.001480 * np.sin(3 * gamma)
    )
    eq_time_min = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
    )

    lat_grid, lon_grid = np.meshgrid(st['wrf_lats'], st['wrf_lons'], indexing='ij')
    lat_rad = np.deg2rad(lat_grid)[None, :, :]  # (1, 70, 35)
    lon_deg = lon_grid[None, :, :]

    def _cos_az(uh_offset):
        tst_min = (utc_h[:, None, None] + uh_offset) * 60.0 + eq_time_min[:, None, None] + 4.0 * lon_deg
        ha = np.deg2rad(tst_min / 4.0 - 180.0)
        d = decl[:, None, None]
        cos_z = np.sin(lat_rad) * np.sin(d) + np.cos(lat_rad) * np.cos(d) * np.cos(ha)
        sin_z = np.sqrt(np.maximum(1.0 - cos_z ** 2, 0.0))
        # Solar azimuth (clockwise from North): sin(az) = -cos(d)*sin(ha)/sin_z, cos(az) = (sin(d)-sin(lat)*cos_z)/(cos(lat)*sin_z)
        denom = np.maximum(np.cos(lat_rad) * sin_z, 1e-5)
        cos_az = np.clip((np.sin(d) - np.sin(lat_rad) * cos_z) / denom, -1.0, 1.0)
        sin_az = np.clip(-np.cos(d) * np.sin(ha) / np.maximum(sin_z, 1e-5), -1.0, 1.0)
        return cos_z, sin_z, cos_az, sin_az

    cos_z, sin_z, cos_az, sin_az = _cos_az(0.0)
    cos_z_p1, _, _, _ = _cos_az(1.0)
    cos_z_m1, _, _, _ = _cos_az(-1.0)
    dcos_dt = 0.5 * (cos_z_p1 - cos_z_m1)

    # Terrain normal: n = (-dz_dx, -dz_dy, 1) / sqrt(1 + dz_dx^2 + dz_dy^2)
    # Sun vector (East, North, Up): (sin_z * sin_az, sin_z * cos_az, cos_z)
    norm_t = np.sqrt(1.0 + dz_dx ** 2 + dz_dy ** 2)[None, :, :]
    cos_inc = (
        cos_z * 1.0
        - sin_z * sin_az * dz_dx[None, :, :]
        - sin_z * cos_az * dz_dy[None, :, :]
    ) / norm_t
    # Zero out when sun is below horizon or self-shaded
    topo_insol = np.where(cos_z > 0.0, np.maximum(cos_inc, 0.0), 0.0)
    cos_z_pos = np.maximum(cos_z, 0.0)

    return np.stack([cos_z_pos, cos_z, dcos_dt, topo_insol], axis=1).astype(np.float32)


def _rolling_past_mean(X, times, hours_back=24, limite=None):
    """Leak-free rolling mean over [t - hours_back, t] using available timestamps < limite."""
    dts = [datetime.strptime(str(t), '%Y%m%d%H') for t in times]
    pos = {dt: i for i, dt in enumerate(dts)}
    lim = None if limite is None else datetime.strptime(limite, '%Y%m%d%H')
    N = len(X)
    out = np.empty_like(X, dtype=np.float32)
    for i, dt in enumerate(dts):
        idxs = []
        for k in range(0, hours_back + 1, 1):
            q = dt - timedelta(hours=k)
            if q in pos and (lim is None or q < lim):
                idxs.append(pos[q])
        if idxs:
            out[i] = X[idxs].mean(axis=0)
        else:
            out[i] = X[i]
    return out


def assemble_features_v6(
    X_raw,
    times,
    static_info,
    st,
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    limite=None,
    causal_mode=False,
    compact_feats=True,
):
    """Assemble enhanced physical v6 coarse (17x13), fine (70x35), and synoptic tensors."""
    tinfo = build_temporal_indices(times, offsets=offsets, limite=limite)
    win_idx = tinfo['win_idx']
    a00_idx = tinfo['anchor00_idx']
    day_idx = tinfo['day_idx']
    day_mask = tinfo['day_mask']
    hours_utc = tinfo['hours_utc']

    if causal_mode:
        h_grid = np.arange(24)[None, :]
        day_mask = day_mask * (h_grid <= hours_utc[:, None]).astype(np.float32)

    N = len(X_raw)
    Xi = interp_gfs_to_wrf(X_raw, st, order=1)  # (N, 70, 35, 4)
    ctx_gfs, syn_mean, _ = compute_gfs_static_context(X_raw, st)

    # Rolling 24h and 72h means omitted in v6-instant to prevent training-day memorization
    w_day = day_mask / np.maximum(day_mask.sum(axis=1, keepdims=True), 1.0)
    X_day = np.einsum('nh,nhijc->nijc', w_day, X_raw[day_idx]).astype(np.float32)
    Xi_day = np.einsum('nh,nhijc->nijc', w_day, Xi[day_idx]).astype(np.float32)

    X_00 = X_raw[a00_idx]
    Xi_00 = Xi[a00_idx]

    # Coarse features: keep compact high-SNR channels (same philosophy as v4 compact_feats)
    X_win = X_raw[win_idx].transpose(0, 1, 4, 2, 3).reshape(N, len(offsets) * 4, 17, 13)
    X_t_c = X_raw.transpose(0, 3, 1, 2)
    X_00_c = X_00.transpose(0, 3, 1, 2)
    ctx_c = ctx_gfs.transpose(0, 3, 1, 2)
    syn_b = np.broadcast_to(syn_mean[:, :, None, None], (N, 4, 17, 13))

    coarse = np.concatenate([
        X_win,
        X_t_c - X_00_c,
        ctx_c[:, :10],
        syn_b,
    ], axis=1).astype(np.float32)

    # Fine dynamic features
    off_list = list(offsets)
    def _get_off(o_target):
        if o_target in off_list:
            return Xi[win_idx[:, off_list.index(o_target)]]
        best = min(off_list, key=lambda q: abs(q - o_target))
        return Xi[win_idx[:, off_list.index(best)]]

    Xi_m1 = _get_off(-1)
    Xi_m3 = _get_off(-3)
    Xi_p1 = _get_off(1) if not causal_mode else Xi

    dz_dx = static_info['dz_dx'][None, :, :]
    dz_dy = static_info['dz_dy'][None, :, :]
    subgrid_dz = static_info['subgrid_dz'][None, :, :]
    p_std = static_info['p_std'][None, :, :]
    barriers = static_info['barriers']  # (4, 70, 35): E, W, N, S

    def _wind_phys(arr):
        u, v = arr[:, :, :, 2], arr[:, :, :, 3]
        upslope = u * dz_dx + v * dz_dy
        cross_slope = -u * dz_dy + v * dz_dx
        spd = np.hypot(u, v)
        orog_block = (
            np.maximum(u, 0.0) * barriers[0][None]
            + np.maximum(-u, 0.0) * barriers[1][None]
            + np.maximum(v, 0.0) * barriers[2][None]
            + np.maximum(-v, 0.0) * barriers[3][None]
        )
        return np.stack([upslope, cross_slope, spd, orog_block], axis=-1).astype(np.float32)

    wphys_t = _wind_phys(Xi)
    wphys_00 = _wind_phys(Xi_00)

    # Thermodynamics: Magnus e, VPD, specific humidity q, dewpoint Td, T - Td, adiabatic T
    e_t, vpd_t = _magnus_e_vpd(Xi[:, :, :, 0], Xi[:, :, :, 1])
    q_t = (0.622 * e_t / np.maximum(p_std - 0.378 * e_t, 200.0)).astype(np.float32)
    ln_e = np.log(np.maximum(e_t, 1e-3) / 6.112)
    td_c = (243.5 * ln_e) / np.maximum(17.67 - ln_e, 1.0)
    td_k = (td_c + 273.15).astype(np.float32)
    t_adiab = (Xi[:, :, :, 1] - 0.0065 * subgrid_dz).astype(np.float32)
    t_minus_td = (t_adiab - td_k).astype(np.float32)

    thermo_v6 = np.stack([e_t, vpd_t, q_t, td_k, t_adiab, t_minus_td], axis=-1).astype(np.float32)

    # Interpolated GFS divergence & vorticity (channels 8 and 9 of ctx_gfs)
    gfs_dv = interp_gfs_to_wrf(ctx_gfs[:, :, :, 8:10], st, order=1)  # (N, 70, 35, 2)

    # Solar topographic geometry (N, 4, 70, 35)
    solar = _solar_topographic_features(times, st, static_info['dz_dx'], static_info['dz_dy'])

    fine_dyn = np.concatenate([
        Xi,
        Xi - Xi_00,
        Xi_p1 - Xi_m1,
        Xi - Xi_m3,
        wphys_t,
        wphys_00,
        thermo_v6,
        gfs_dv,
    ], axis=-1).transpose(0, 3, 1, 2).astype(np.float32)
    fine_dyn = np.concatenate([fine_dyn, solar], axis=1).astype(np.float32)

    syn_00 = syn_mean[a00_idx]
    syn_vec = np.concatenate([syn_mean, syn_00, syn_mean - syn_00], axis=-1).astype(np.float32)

    return {
        'coarse': coarse,
        'fine_dyn': fine_dyn,
        'Xi': Xi,
        'Xi_00': Xi_00,
        'Xi_day': Xi_day,
        'syn_mean': syn_mean,
        'syn_vec': syn_vec,
        'hours_utc': hours_utc,
        'anchor00_lead': (hours_utc.astype(np.float32) - tinfo['anchor00_hour']),
        'anchor00_exact': tinfo['anchor00_exact'],
        'day_idx': day_idx,
        'day_mask': day_mask,
    }
