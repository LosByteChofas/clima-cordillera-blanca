"""Physical feature engineering v8 for Andean 3 km WRF downscaling.

Extends v6 with high-SNR domain-invariant physics:
1. Static microclimate terrain features (26 ch):
   - Sky-View Factor (8-direction horizon openness up to 24 km) for nocturnal cooling (06-12 UTC).
   - Valley depth (local max - DEM) & ridge exposure (DEM - local min) + aerodynamic roughness.
   - Slopes rotated to the Cordillera Blanca axis (~32 deg NW-SE).
2. Dynamic atmospheric physics:
   - Cordillera-rotated wind (along-valley vs cross-ridge).
   - Continuous wind-aligned upwind barrier height & local Froude number proxy.
   - Semi-Lagrangian back-trajectory advection (1h & 3h upstream GFS difference).
   - Equivalent potential temperature proxy (convective instability for 18-21 UTC).
3. Optional strict intra-day windowing (`intra_day=True`) that respects the 00 UTC WRF reset.
"""
from datetime import datetime, timedelta
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, minimum_filter, uniform_filter

from train.v4.common import (
    _magnus_e_vpd,
    build_temporal_indices,
    compute_gfs_static_context,
    interp_gfs_to_wrf,
)
from train.v4.features_v6 import _solar_topographic_features, build_static_features_v6

# Cordillera Blanca strikes roughly 32 deg W of N (NW-SE axis)
_CB_THETA = np.deg2rad(32.0)
_CB_ALONG_X = -np.sin(_CB_THETA)  # East component of NW along-axis unit vector
_CB_ALONG_Y = np.cos(_CB_THETA)   # North component
_CB_CROSS_X = np.cos(_CB_THETA)   # East component of NE cross-ridge unit vector
_CB_CROSS_Y = np.sin(_CB_THETA)   # North component


def _compute_sky_view_factor(dem, dx_m, dy_m, max_radius=8):
    """Approximate topographic Sky-View Factor (0..1) over 8 compass directions."""
    H, W = dem.shape
    pad = np.pad(dem, max_radius, mode='edge')
    dirs = [
        (0, 1), (0, -1), (1, 0), (-1, 0),
        (1, 1), (1, -1), (-1, 1), (-1, -1),
    ]
    svf_accum = np.zeros((H, W), dtype=np.float64)
    for dr, dc in dirs:
        max_tan = np.zeros((H, W), dtype=np.float64)
        step_dist = np.hypot(dr * dy_m, dc * dx_m)  # (H, 1) or scalar
        for k in range(1, max_radius + 1):
            r0 = max_radius + k * dr
            c0 = max_radius + k * dc
            nbr = pad[r0:r0 + H, c0:c0 + W]
            tan_el = (nbr - dem) / np.maximum(k * step_dist, 1.0)
            max_tan = np.maximum(max_tan, tan_el)
        # Horizon elevation angle alpha = atan(max_tan); sky openness ~ cos^2(alpha) = 1 / (1 + tan^2)
        svf_accum += 1.0 / (1.0 + max_tan ** 2)
    return (svf_accum / len(dirs)).astype(np.float32)


def build_static_features_v8(st):
    """Build 26-channel static terrain features + raw physical fields for v8 dynamic physics."""
    base_v6 = build_static_features_v6(st)
    dem = np.asarray(st['dem'], dtype=np.float64)
    phi = np.deg2rad(np.asarray(st['wrf_lats'], dtype=np.float64))
    lam = np.deg2rad(np.asarray(st['wrf_lons'], dtype=np.float64))
    R = 6371000.0
    dx_1d = (R * np.cos(phi) * np.gradient(lam).mean())[:, None]  # (70, 1) m/col
    dy_m = float(R * np.gradient(phi).mean())                     # scalar m/row

    svf = _compute_sky_view_factor(dem, dx_1d, dy_m, max_radius=8)
    valley_depth = (maximum_filter(dem, size=11, mode='nearest') - dem).astype(np.float32)
    ridge_exp = (dem - minimum_filter(dem, size=11, mode='nearest')).astype(np.float32)
    dem_mean3 = uniform_filter(dem, size=3, mode='nearest')
    dem_sq3 = uniform_filter(dem ** 2, size=3, mode='nearest')
    roughness = np.sqrt(np.maximum(dem_sq3 - dem_mean3 ** 2, 0.0)).astype(np.float32)

    dz_dx = base_v6['dz_dx']
    dz_dy = base_v6['dz_dy']
    slope_along = (dz_dx * _CB_ALONG_X + dz_dy * _CB_ALONG_Y).astype(np.float32)
    slope_cross = (dz_dx * _CB_CROSS_X + dz_dy * _CB_CROSS_Y).astype(np.float32)

    extra_raw = np.stack([
        svf,
        valley_depth,
        ridge_exp,
        roughness,
        slope_along,
        slope_cross,
    ], axis=0).astype(np.float32)

    mu = extra_raw.mean(axis=(1, 2), keepdims=True)
    sd = np.maximum(extra_raw.std(axis=(1, 2), keepdims=True), 1e-6)
    extra_norm = ((extra_raw - mu) / sd).astype(np.float32)

    out = dict(base_v6)
    out['norm'] = np.concatenate([base_v6['norm'], extra_norm], axis=0).astype(np.float32)  # (26, 70, 35)
    out['dem'] = dem.astype(np.float32)
    out['dx_m'] = dx_1d.astype(np.float32)
    out['dy_m'] = np.float32(dy_m)
    out['svf'] = svf
    out['valley_depth'] = valley_depth
    return out


def _build_intraday_win_idx(times, offsets, limite=None):
    """Temporal window indices strictly clamped inside the same UTC day (respects 00 UTC WRF reset)."""
    times_str = [str(t) for t in times]
    hs = [datetime.strptime(t, '%Y%m%d%H') for t in times_str]
    pos = {t: i for i, t in enumerate(hs)}
    lim = None if limite is None else datetime.strptime(limite, '%Y%m%d%H')

    def _allowed(dt_obj, same_date):
        return (
            (dt_obj in pos)
            and (dt_obj.date() == same_date)
            and (lim is None or dt_obj < lim)
        )

    n = len(hs)
    win_idx = np.zeros((n, len(offsets)), dtype=np.int64)
    for i, t in enumerate(hs):
        d = t.date()
        disp = {o: pos[t + timedelta(hours=o)] for o in offsets if _allowed(t + timedelta(hours=o), d)}
        if not disp:
            disp = {0: i}
        for j, o in enumerate(offsets):
            if o in disp:
                win_idx[i, j] = disp[o]
            else:
                nearest = min(disp, key=lambda q: (abs(q - o), abs(q), q))
                win_idx[i, j] = disp[nearest]
    return win_idx


def _continuous_upwind_barrier_and_advection(Xi, Xi_m1, Xi_m3, dem, dx_m, dy_m):
    """Compute wind-aligned continuous upwind barrier, Froude proxy, and semi-Lagrangian advection."""
    N, H, W, _ = Xi.shape
    rr, cc = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing='ij')

    u = Xi[..., 2]
    v = Xi[..., 3]
    spd = np.hypot(u, v)
    inv_spd = 1.0 / np.maximum(spd, 0.25)
    ux = u * inv_spd  # unit wind East
    uy = v * inv_spd  # unit wind North (row index increases Northward in WRF grid!)

    # Sample DEM upwind at distances 1, 2, 4, 6 cells along (-ux, -uy)
    max_up_dz = np.zeros((N, H, W), dtype=np.float32)
    dem_f32 = dem.astype(np.float32)
    for step in (1.0, 2.0, 4.0, 6.0):
        rq = np.clip(rr[None] - step * uy, 0.0, H - 1.0)
        cq = np.clip(cc[None] - step * ux, 0.0, W - 1.0)
        # Vectorized map_coordinates by flattening (N*H*W)
        z_up = map_coordinates(dem_f32, [rq.ravel(), cq.ravel()], order=1, mode='nearest').reshape(N, H, W)
        max_up_dz = np.maximum(max_up_dz, z_up - dem_f32[None])

    froude_proxy = (spd / np.sqrt(max_up_dz + 50.0)).astype(np.float32)

    # Semi-Lagrangian back-trajectory at dt = 1h (3600s) and 3h (10800s)
    # Row increases Northward (+v), Col increases Eastward (+u)
    dx_bc = dx_m[None, :, :]  # (1, 70, 1)
    dy_s = float(dy_m)
    dr_1h = np.clip((v * 3600.0) / dy_s, -8.0, 8.0)
    dc_1h = np.clip((u * 3600.0) / dx_bc, -8.0, 8.0)
    rq_1h = np.clip(rr[None] - dr_1h, 0.0, H - 1.0)
    cq_1h = np.clip(cc[None] - dc_1h, 0.0, W - 1.0)

    adv_1h_diff = np.empty((N, H, W, 4), dtype=np.float32)
    for n in range(N):
        coords = [rq_1h[n], cq_1h[n]]
        for ch in range(4):
            up_val = map_coordinates(Xi_m1[n, :, :, ch], coords, order=1, mode='nearest')
            adv_1h_diff[n, :, :, ch] = up_val - Xi[n, :, :, ch]

    dr_3h = np.clip((v * 10800.0) / dy_s, -15.0, 15.0)
    dc_3h = np.clip((u * 10800.0) / dx_bc, -15.0, 15.0)
    rq_3h = np.clip(rr[None] - dr_3h, 0.0, H - 1.0)
    cq_3h = np.clip(cc[None] - dc_3h, 0.0, W - 1.0)

    # 3h advection for T and RH (key synoptic airmass arrival)
    adv_3h_trh = np.empty((N, H, W, 2), dtype=np.float32)
    for n in range(N):
        coords = [rq_3h[n], cq_3h[n]]
        for ch in range(2):
            up_val = map_coordinates(Xi_m3[n, :, :, ch], coords, order=1, mode='nearest')
            adv_3h_trh[n, :, :, ch] = up_val - Xi[n, :, :, ch]

    return max_up_dz, froude_proxy, adv_1h_diff, adv_3h_trh


def assemble_features_v8(
    X_raw,
    times,
    static_info,
    st,
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    limite=None,
    causal_mode=False,
    compact_feats=True,
    intra_day=True,
):
    """Assemble enhanced physical v8 coarse (17x13), fine (70x35), and synoptic tensors."""
    tinfo = build_temporal_indices(times, offsets=offsets, limite=limite)
    win_idx = _build_intraday_win_idx(times, offsets=offsets, limite=limite) if intra_day else tinfo['win_idx']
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

    w_day = day_mask / np.maximum(day_mask.sum(axis=1, keepdims=True), 1.0)
    Xi_day = np.einsum('nh,nhijc->nijc', w_day, Xi[day_idx]).astype(np.float32)

    X_00 = X_raw[a00_idx]
    Xi_00 = Xi[a00_idx]

    # Coarse features (same compact high-SNR layout as v6)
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
    barriers = static_info['barriers']

    def _wind_phys(arr):
        u, v = arr[:, :, :, 2], arr[:, :, :, 3]
        upslope = u * dz_dx + v * dz_dy
        cross_slope = -u * dz_dy + v * dz_dx
        spd = np.hypot(u, v)
        u_along_cb = u * _CB_ALONG_X + v * _CB_ALONG_Y
        u_cross_cb = u * _CB_CROSS_X + v * _CB_CROSS_Y
        orog_block = (
            np.maximum(u, 0.0) * barriers[0][None]
            + np.maximum(-u, 0.0) * barriers[1][None]
            + np.maximum(v, 0.0) * barriers[2][None]
            + np.maximum(-v, 0.0) * barriers[3][None]
        )
        return np.stack([upslope, cross_slope, spd, orog_block, u_along_cb, u_cross_cb], axis=-1).astype(np.float32)

    wphys_t = _wind_phys(Xi)
    wphys_00 = _wind_phys(Xi_00)

    # Continuous wind-aligned upwind barrier + Froude + semi-Lagrangian advection
    max_up_dz, froude_proxy, adv_1h_diff, adv_3h_trh = _continuous_upwind_barrier_and_advection(
        Xi, Xi_m1, Xi_m3, static_info['dem'], static_info['dx_m'], static_info['dy_m']
    )

    # Thermodynamics: Magnus e, VPD, specific humidity q, Td, T_adiab, T-Td, theta_e_proxy
    e_t, vpd_t = _magnus_e_vpd(Xi[:, :, :, 0], Xi[:, :, :, 1])
    q_t = (0.622 * e_t / np.maximum(p_std - 0.378 * e_t, 200.0)).astype(np.float32)
    ln_e = np.log(np.maximum(e_t, 1e-3) / 6.112)
    td_c = (243.5 * ln_e) / np.maximum(17.67 - ln_e, 1.0)
    td_k = (td_c + 273.15).astype(np.float32)
    t_adiab = (Xi[:, :, :, 1] - 0.0065 * subgrid_dz).astype(np.float32)
    t_minus_td = np.maximum(t_adiab - td_k, 0.0).astype(np.float32)
    theta_e_proxy = (t_adiab + 2.5 * (q_t * 1000.0)).astype(np.float32)

    thermo_v8 = np.stack([e_t, vpd_t, q_t, td_k, t_adiab, t_minus_td, theta_e_proxy], axis=-1).astype(np.float32)
    gfs_dv = interp_gfs_to_wrf(ctx_gfs[:, :, :, 8:10], st, order=1)
    solar = _solar_topographic_features(times, st, static_info['dz_dx'], static_info['dz_dy'])

    fine_dyn = np.concatenate([
        Xi,
        Xi - Xi_00,
        Xi_p1 - Xi_m1,
        Xi - Xi_m3,
        wphys_t,
        wphys_00,
        max_up_dz[..., None],
        froude_proxy[..., None],
        adv_1h_diff,
        adv_3h_trh,
        thermo_v8,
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
