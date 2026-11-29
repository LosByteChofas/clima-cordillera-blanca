"""Core leak-free data loading, temporal windowing, physical feature engineering,
exact Kaggle metric evaluation, and differentiable metric loss for v4 models.
"""
import os
from datetime import datetime, timedelta
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter

VARS = ('RH', 'T', 'U', 'V')
S_SCALE = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float32)

SPLITS = {
    'dev': ('2024060100', '2024061523'),
    'hold': ('2024061600', '2024063023'),
    'full': (None, None),
}


def load_raw_data(data_dir='data'):
    """Load official train, test, and static npz files."""
    with np.load(os.path.join(data_dir, 'train.npz')) as f:
        X_tr = f['X'].astype(np.float32)
        Y_tr = f['Y'].astype(np.float32)
        times_tr = f['times'].astype(str)
    with np.load(os.path.join(data_dir, 'test.npz')) as f:
        X_te = f['X'].astype(np.float32)
        times_te = f['times'].astype(str)
    with np.load(os.path.join(data_dir, 'static.npz')) as f:
        static = {k: f[k] for k in f.files}
    return X_tr, Y_tr, times_tr, X_te, times_te, static


def get_split_masks(times, split):
    """Return boolean (train_mask, val_mask) and cutoff timestamp `limite`."""
    times = np.asarray(times).astype(str)
    if split == 'full':
        return np.ones(len(times), dtype=bool), np.zeros(len(times), dtype=bool), None
    start, end = SPLITS[split]
    tr_mask = times < start
    va_mask = (times >= start) & (times <= end)
    return tr_mask, va_mask, start


def evaluate_predictions(Y_pred, Y_true, times, label=''):
    """Compute exact Kaggle metric on scored hours (h % 3 == 0) + diagnostics."""
    times = np.asarray(times).astype(str)
    hours = np.array([int(t[-2:]) for t in times])
    scored = (hours % 3 == 0)
    assert scored.any(), "No scored hours (h % 3 == 0) in evaluation slice."

    Yp = np.asarray(Y_pred, dtype=np.float64)[scored]
    Yt = np.asarray(Y_true, dtype=np.float64)[scored]
    hs = hours[scored]

    diff = Yp - Yt
    rmse = np.sqrt(np.mean(diff ** 2, axis=(0, 1, 2)))
    rmse_s = rmse / S_SCALE
    score = float(1.0 - rmse_s.mean())
    bias = np.mean(diff, axis=(0, 1, 2))

    def _subset_score(mask):
        if not mask.any():
            return float('nan'), np.full(4, float('nan'))
        r = np.sqrt(np.mean(diff[mask] ** 2, axis=(0, 1, 2))) / S_SCALE
        return float(1.0 - r.mean()), r

    score_00, rmse_s_00 = _subset_score(hs == 0)
    score_03_21, rmse_s_03_21 = _subset_score(hs > 0)

    by_hour = {}
    for h in range(0, 24, 3):
        s_h, _ = _subset_score(hs == h)
        by_hour[h] = s_h

    return {
        'label': label,
        'n_scored_hours': int(scored.sum()),
        'score': score,
        'score_00': score_00,
        'score_03_21': score_03_21,
        'rmse': rmse.tolist(),
        'rmse_s': rmse_s.tolist(),
        'rmse_s_00': rmse_s_00.tolist(),
        'rmse_s_03_21': rmse_s_03_21.tolist(),
        'bias': bias.tolist(),
        'by_hour': by_hour,
    }


def format_eval(res):
    """Readable single-line summary of evaluate_predictions output."""
    rs = res['rmse_s']
    b = res['bias']
    return (
        f"{res['label']:28s} | score={res['score']:.5f} "
        f"(00h={res['score_00']:.4f}, 03-21={res['score_03_21']:.4f}) | "
        f"RMSE/S=[{rs[0]:.4f}, {rs[1]:.4f}, {rs[2]:.4f}, {rs[3]:.4f}] | "
        f"bias=[{b[0]:+.2f}, {b[1]:+.2f}, {b[2]:+.2f}, {b[3]:+.2f}]"
    )


def build_temporal_indices(times, offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6), limite=None):
    """Build exact UTC-timestamp indices for windows, same-day 00 UTC anchor, and full day.

    When `limite` (YYYYMMDDHH str) is given, any timestamp >= `limite` is invisible
    to all lookups so validation data can never leak into training features.
    """
    times_str = [str(t) for t in times]
    hs = [datetime.strptime(t, '%Y%m%d%H') for t in times_str]
    pos = {t: i for i, t in enumerate(hs)}
    lim = None if limite is None else datetime.strptime(limite, '%Y%m%d%H')

    def _allowed(dt_obj):
        return (dt_obj in pos) and (lim is None or dt_obj < lim)

    n = len(hs)
    win_idx = np.zeros((n, len(offsets)), dtype=np.int64)
    anchor00_idx = np.zeros(n, dtype=np.int64)
    anchor00_hour = np.zeros(n, dtype=np.float32)
    anchor00_exact = np.zeros(n, dtype=np.float32)
    day_idx = np.zeros((n, 24), dtype=np.int64)
    day_mask = np.zeros((n, 24), dtype=np.float32)

    for i, t in enumerate(hs):
        is_val_row = (lim is not None and t >= lim)
        # 1) Window offsets
        disp = {o: pos[t + timedelta(hours=o)] for o in offsets if _allowed(t + timedelta(hours=o))}
        if not disp and is_val_row:
            # Should only occur if we queried a val row with train limite; guard safely
            disp = {0: i}
        for j, o in enumerate(offsets):
            if o in disp:
                win_idx[i, j] = disp[o]
            else:
                nearest = min(disp, key=lambda q: (abs(q - o), abs(q), q)) if disp else None
                win_idx[i, j] = disp[nearest] if nearest is not None else i

        # 2) Same-day 00 UTC anchor and 24-hour day table
        day_start = t.replace(hour=0)
        avail_day = {}
        for h in range(24):
            dt_h = day_start + timedelta(hours=h)
            if _allowed(dt_h):
                avail_day[h] = pos[dt_h]
                day_idx[i, h] = pos[dt_h]
                day_mask[i, h] = 1.0
            else:
                day_idx[i, h] = i  # placeholder, masked out by day_mask=0

        if 0 in avail_day:
            anchor00_idx[i] = avail_day[0]
            anchor00_hour[i] = 0.0
            anchor00_exact[i] = 1.0
        elif avail_day:
            first_h = min(avail_day.keys())
            anchor00_idx[i] = avail_day[first_h]
            anchor00_hour[i] = float(first_h)
            anchor00_exact[i] = 0.0
        else:
            anchor00_idx[i] = i
            anchor00_hour[i] = float(t.hour)
            anchor00_exact[i] = 0.0

    hours_utc = np.array([t.hour for t in hs], dtype=np.int64)
    return {
        'win_idx': win_idx,
        'offsets': tuple(offsets),
        'anchor00_idx': anchor00_idx,
        'anchor00_hour': anchor00_hour,
        'anchor00_exact': anchor00_exact,
        'day_idx': day_idx,
        'day_mask': day_mask,
        'hours_utc': hours_utc,
    }


def compute_grid_sample_coords(st):
    """Compute normalized grid_sample coordinates (1, 70, 35, 2) for GFS (17x13) -> WRF (70x35)."""
    lat, lon = np.meshgrid(st['wrf_lats'], st['wrf_lons'], indexing='ij')
    nc = lambda c, e: (c - e[0]) / (e[-1] - e[0]) * 2.0 - 1.0
    grid = np.stack([nc(lon, st['gfs_lons']), nc(lat, st['gfs_lats'])], axis=-1).astype(np.float32)
    return grid[None]  # (1, 70, 35, 2)


def interp_gfs_to_wrf(X, st, order=1):
    """Interpolate GFS (N, 17, 13, C) to WRF grid (N, 70, 35, C) using exact lat/lon."""
    glat, glon, wlat, wlon = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons']
    ri = (glat[0] - wlat) / (glat[0] - glat[1])
    ci = (wlon - glon[0]) / (glon[1] - glon[0])
    RI, CI = np.meshgrid(ri, ci, indexing='ij')
    N, _, _, C = X.shape
    out = np.empty((N, 70, 35, C), dtype=np.float32)
    for n in range(N):
        for v in range(C):
            out[n, :, :, v] = map_coordinates(X[n, :, :, v], [RI, CI], order=order, mode='nearest')
    return out


def build_static_features(st):
    """Build physical 3 km terrain features (14, 70, 35) and raw physical slopes (dz_dx, dz_dy)."""
    dem = np.asarray(st['dem'], dtype=np.float64)
    phi = np.deg2rad(np.asarray(st['wrf_lats'], dtype=np.float64))
    lam = np.deg2rad(np.asarray(st['wrf_lons'], dtype=np.float64))
    R = 6371000.0
    dx_1d = R * np.cos(phi) * np.gradient(lam).mean()  # (70,) meters per grid col
    dy = R * np.gradient(phi).mean()                    # scalar meters per grid row (positive Northward)

    dz_dx = np.gradient(dem, axis=1) / dx_1d[:, None]   # positive slope facing West (rises Eastward)
    dz_dy = np.gradient(dem, axis=0) / dy               # positive slope rising Northward

    d2z_dx2 = np.gradient(dz_dx, axis=1) / dx_1d[:, None]
    d2z_dy2 = np.gradient(dz_dy, axis=0) / dy
    laplacian = d2z_dx2 + d2z_dy2

    slope_mag = np.hypot(dz_dx, dz_dy)
    aspect_w = slope_mag / (slope_mag + 0.05)
    aspect = np.arctan2(dz_dy, dz_dx)
    aspect_sin = np.sin(aspect) * aspect_w
    aspect_cos = np.cos(aspect) * aspect_w

    dem_smooth = gaussian_filter(dem, sigma=4.5, mode='nearest')
    subgrid_dz = dem - dem_smooth

    tpi_3 = dem - uniform_filter(dem, size=3, mode='nearest')
    tpi_7 = dem - uniform_filter(dem, size=7, mode='nearest')
    tpi_15 = dem - uniform_filter(dem, size=15, mode='nearest')

    lat_grid, lon_grid = np.meshgrid(st['wrf_lats'], st['wrf_lons'], indexing='ij')

    raw_stack = np.stack([
        dem, dem_smooth, subgrid_dz,
        dz_dx, dz_dy, slope_mag, aspect_sin, aspect_cos, laplacian,
        tpi_3, tpi_7, tpi_15,
        lat_grid, lon_grid,
    ], axis=0).astype(np.float32)

    mu = raw_stack.mean(axis=(1, 2), keepdims=True)
    sd = np.maximum(raw_stack.std(axis=(1, 2), keepdims=True), 1e-6)
    norm_stack = ((raw_stack - mu) / sd).astype(np.float32)

    return {
        'norm': norm_stack,                    # (14, 70, 35)
        'dz_dx': dz_dx.astype(np.float32),     # (70, 35) m/m
        'dz_dy': dz_dy.astype(np.float32),     # (70, 35) m/m
        'grid': compute_grid_sample_coords(st) # (1, 70, 35, 2)
    }


def _magnus_e_vpd(rh, temp_k):
    """Compute vapor pressure (hPa) and vapor pressure deficit VPD (hPa) from RH (%) and T (K)."""
    t_c = temp_k - 273.15
    es = 6.112 * np.exp(np.clip(17.67 * t_c / np.maximum(t_c + 243.5, 50.0), -20.0, 20.0))
    e = np.clip(rh, 0.0, 120.0) * 0.01 * es
    vpd = es - e
    return e.astype(np.float32), vpd.astype(np.float32)


def compute_gfs_static_context(X, st):
    """Precompute GFS spatial derivatives and synoptic summary per sample (N, C_gfs, 17, 13)."""
    glat = np.deg2rad(np.asarray(st['gfs_lats'], dtype=np.float64))
    glon = np.deg2rad(np.asarray(st['gfs_lons'], dtype=np.float64))
    R = 6371000.0
    dx = R * np.cos(glat)[:, None] * abs(float(glon[1] - glon[0]))  # (17, 1)
    dy = R * abs(float(glat[1] - glat[0]))                            # scalar; gfs row 0 = North!

    X64 = X.astype(np.float64)
    dX_dx = np.gradient(X64, axis=2) / dx[None, :, :, None]
    dX_dy = -np.gradient(X64, axis=1) / dy  # minus because row index increases Southward
    div = dX_dx[:, :, :, 2:3] + dX_dy[:, :, :, 3:4]
    vort = dX_dx[:, :, :, 3:4] - dX_dy[:, :, :, 2:3]
    s3 = uniform_filter(X64, size=(1, 3, 3, 1), mode='nearest') - X64
    s5 = uniform_filter(X64, size=(1, 5, 5, 1), mode='nearest') - X64

    # Scale spatial gradients nicely to O(1) units (multiply m^-1 by 1e5 ~ per 100 km)
    scale_grad = 1e5
    ctx = np.concatenate([
        dX_dx * scale_grad,
        dX_dy * scale_grad,
        div * scale_grad,
        vort * scale_grad,
        s3,
        s5,
    ], axis=-1).astype(np.float32)  # (N, 17, 13, 18)

    syn_mean = X.mean(axis=(1, 2)).astype(np.float32)  # (N, 4)
    syn_std = X.std(axis=(1, 2)).astype(np.float32)    # (N, 4)
    return ctx, syn_mean, syn_std


def assemble_features_for_split(
    X_raw,
    times,
    static_info,
    st,
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    limite=None,
    causal_mode=False,
    compact_feats=False,
):
    """Build leak-free coarse (17x13), fine (70x35), global synoptic, and base Xi tensors.

    If `causal_mode=True`, same-day mean only averages hours <= current hour t (up to t),
    and future offsets > 0 are expected not to be used.
    If `compact_feats=True`, prunes day-identifying averages (X_day/Xi_day/syn_00) and keeps
    high-SNR local synoptic + physical features to prevent training-day memorization.
    """
    tinfo = build_temporal_indices(times, offsets=offsets, limite=limite)
    win_idx = tinfo['win_idx']          # (N, NV)
    a00_idx = tinfo['anchor00_idx']     # (N,)
    day_idx = tinfo['day_idx']          # (N, 24)
    day_mask = tinfo['day_mask']        # (N, 24)
    hours_utc = tinfo['hours_utc']      # (N,)

    if causal_mode:
        # Mask out future hours within the same UTC day
        h_grid = np.arange(24)[None, :]
        day_mask = day_mask * (h_grid <= hours_utc[:, None]).astype(np.float32)

    N = len(X_raw)
    # 1) Interpolate GFS -> WRF grid once
    Xi = interp_gfs_to_wrf(X_raw, st, order=1)  # (N, 70, 35, 4)
    ctx_gfs, syn_mean, syn_std = compute_gfs_static_context(X_raw, st)

    # 2) Compute day-mean GFS on 17x13 and 70x35 cleanly via vectorized gather
    # day_mask shape: (N, 24)
    w_day = day_mask / np.maximum(day_mask.sum(axis=1, keepdims=True), 1.0)
    X_day = np.einsum('nh,nhijc->nijc', w_day, X_raw[day_idx]).astype(np.float32)       # (N, 17, 13, 4)
    Xi_day = np.einsum('nh,nhijc->nijc', w_day, Xi[day_idx]).astype(np.float32)         # (N, 70, 35, 4)

    X_00 = X_raw[a00_idx]    # (N, 17, 13, 4)
    Xi_00 = Xi[a00_idx]      # (N, 70, 35, 4)

    # Coarse features (N, C_coarse, 17, 13)
    # Channels: window frames (NV*4) + X_00 (4) + (X_t - X_00) (4) + X_day (4) + ctx_gfs(t) (18) + syn_mean_bcast (4) + syn_00_bcast (4)
    X_win = X_raw[win_idx].transpose(0, 1, 4, 2, 3).reshape(N, len(offsets) * 4, 17, 13)
    X_t_c = X_raw.transpose(0, 3, 1, 2)
    X_00_c = X_00.transpose(0, 3, 1, 2)
    X_day_c = X_day.transpose(0, 3, 1, 2)
    ctx_c = ctx_gfs.transpose(0, 3, 1, 2)
    syn_b = np.broadcast_to(syn_mean[:, :, None, None], (N, 4, 17, 13))
    syn_00_b = np.broadcast_to(syn_mean[a00_idx][:, :, None, None], (N, 4, 17, 13))

    if compact_feats:
        # Keep window frames + (X_t - X_00) + derivatives/div/vort (first 10 ch of ctx_gfs) + instant syn_mean
        coarse = np.concatenate([
            X_win,
            X_t_c - X_00_c,
            ctx_c[:, :10],
            syn_b,
        ], axis=1).astype(np.float32)
    else:
        coarse = np.concatenate([
            X_win,
            X_00_c,
            X_t_c - X_00_c,
            X_day_c,
            ctx_c,
            syn_b,
            syn_00_b,
        ], axis=1).astype(np.float32)

    # Fine physics features on 70x35
    # Temporal tendencies from nearest offset lookups in `win_idx`
    off_list = list(offsets)
    def _get_off(o_target):
        if o_target in off_list:
            return Xi[win_idx[:, off_list.index(o_target)]]
        # Fallback to closest available offset
        best = min(off_list, key=lambda q: abs(q - o_target))
        return Xi[win_idx[:, off_list.index(best)]]

    Xi_m1 = _get_off(-1)
    Xi_m3 = _get_off(-3)
    Xi_p1 = _get_off(1) if not causal_mode else Xi
    Xi_p3 = _get_off(3) if not causal_mode else Xi

    dz_dx = static_info['dz_dx'][None, :, :]  # (1, 70, 35)
    dz_dy = static_info['dz_dy'][None, :, :]

    def _wind_phys(arr):
        u, v = arr[:, :, :, 2], arr[:, :, :, 3]
        upslope = u * dz_dx + v * dz_dy
        cross_slope = -u * dz_dy + v * dz_dx
        spd = np.hypot(u, v)
        return np.stack([upslope, cross_slope, spd], axis=-1).astype(np.float32)

    wphys_t = _wind_phys(Xi)
    wphys_00 = _wind_phys(Xi_00)

    e_t, vpd_t = _magnus_e_vpd(Xi[:, :, :, 0], Xi[:, :, :, 1])
    e_00, vpd_00 = _magnus_e_vpd(Xi_00[:, :, :, 0], Xi_00[:, :, :, 1])
    thermo = np.stack([e_t, vpd_t, e_00, vpd_00], axis=-1).astype(np.float32)

    if compact_feats:
        # 24 high-SNR physical channels without day-ID memorizers:
        # Xi(4) + (Xi-Xi00)(4) + (Xi_p1-Xi_m1)(4) + (Xi-Xi_m3)(4) + wphys_t(3) + wphys_00(3) + (e_t, vpd_t)(2)
        fine_dyn = np.concatenate([
            Xi,
            Xi - Xi_00,
            Xi_p1 - Xi_m1,
            Xi - Xi_m3,
            wphys_t,
            wphys_00,
            np.stack([e_t, vpd_t], axis=-1).astype(np.float32),
        ], axis=-1).transpose(0, 3, 1, 2).astype(np.float32)
    else:
        fine_dyn = np.concatenate([
            Xi,
            Xi_00,
            Xi - Xi_00,
            Xi_day,
            Xi - Xi_day,
            Xi_p1 - Xi_m1,
            Xi - Xi_m3,
            Xi_p3 - Xi,
            wphys_t,
            wphys_00,
            thermo,
        ], axis=-1).transpose(0, 3, 1, 2).astype(np.float32)

    # Global synoptic summary vector (N, 12): syn_mean (4), syn_00 (4), syn_mean - syn_00 (4)
    syn_00 = syn_mean[a00_idx]
    syn_vec = np.concatenate([syn_mean, syn_00, syn_mean - syn_00], axis=-1).astype(np.float32)

    return {
        'coarse': coarse,             # (N, C_c, 17, 13)
        'fine_dyn': fine_dyn,         # (N, 42, 70, 35)
        'Xi': Xi,                     # (N, 70, 35, 4)
        'Xi_00': Xi_00,               # (N, 70, 35, 4)
        'Xi_day': Xi_day,             # (N, 70, 35, 4)
        'syn_mean': syn_mean,         # (N, 4)
        'syn_vec': syn_vec,           # (N, 12)
        'hours_utc': hours_utc,       # (N,)
        'anchor00_lead': (hours_utc.astype(np.float32) - tinfo['anchor00_hour']),
        'anchor00_exact': tinfo['anchor00_exact'],
        'day_idx': day_idx,
        'day_mask': day_mask,
    }


def compute_channel_stats(arr, mask):
    """Compute per-channel (1, C, 1, 1) mean and std strictly over `mask` rows."""
    sub = arr[mask]
    mu = sub.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    sd = np.maximum(sub.std(axis=(0, 2, 3), keepdims=True), 1e-6).astype(np.float32)
    return mu, sd


def _harmonics(hours_utc, K=3):
    ang = 2.0 * np.pi * np.asarray(hours_utc, dtype=np.float32) / 24.0
    cols = []
    for k in range(1, K + 1):
        cols.append(np.sin(k * ang))
        cols.append(np.cos(k * ang))
    return np.stack(cols, axis=1)  # (N, 2*K)


def _ridge_features(feat_dict, mask, syn_mu, syn_sd, x_mu, x_sd):
    """Build compact (N, P, F) physical regression features per pixel."""
    Xi = feat_dict['Xi'][mask]          # (N, 70, 35, 4)
    Xi_00 = feat_dict['Xi_00'][mask]
    Xi_day = feat_dict['Xi_day'][mask]
    syn = (feat_dict['syn_mean'][mask] - syn_mu) / syn_sd  # (N, 4)
    h = feat_dict['hours_utc'][mask]
    n = Xi.shape[0]
    P = 70 * 35

    x_cur = ((Xi - x_mu) / x_sd).reshape(n, P, 4)
    x_00 = ((Xi_00 - x_mu) / x_sd).reshape(n, P, 4)
    x_day = ((Xi_day - x_mu) / x_sd).reshape(n, P, 4)
    H = _harmonics(h, K=3)  # (n, 6)

    parts = [
        x_cur,
        x_00 - x_cur,
        x_day - x_cur,
        np.broadcast_to(syn[:, None, :], (n, P, 4)),
        np.broadcast_to(H[:, None, :], (n, P, H.shape[1])),
    ]
    # Interactions between first-harmonic diurnal cycle and moisture/temp + synoptic regime
    for f in range(2):
        parts.append(H[:, None, f:f + 1] * x_day[:, :, 0:2])
        parts.append(H[:, None, f:f + 1] * (x_cur - x_day))
    return np.concatenate(parts, axis=2).astype(np.float32)  # (N, 2450, 28)


def fit_predict_ridge_baseline(feat_dict, Y_true, tr_mask, eval_masks, lam=40.0, residual_over_xi=True):
    """Fit separate 00-UTC and >00-UTC per-pixel Ridge models strictly on `tr_mask`.

    When residual_over_xi=True, fits (Y - Xi) so regularization shrinks toward physical GFS Xi
    rather than wet-season climatology.
    """
    h_tr = feat_dict['hours_utc'][tr_mask]
    Xi_tr = feat_dict['Xi'][tr_mask]
    x_mu = Xi_tr.mean(axis=(0, 1, 2), keepdims=True).astype(np.float32)
    x_sd = np.maximum(Xi_tr.std(axis=(0, 1, 2), keepdims=True), 1e-6).astype(np.float32)
    syn_mu = feat_dict['syn_mean'][tr_mask].mean(axis=0, keepdims=True).astype(np.float32)
    syn_sd = np.maximum(feat_dict['syn_mean'][tr_mask].std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    F_tr = _ridge_features(feat_dict, tr_mask, syn_mu, syn_sd, x_mu, x_sd)
    Y_target = (Y_true[tr_mask] - Xi_tr) if residual_over_xi else Y_true[tr_mask]
    Y_tr_flat = Y_target.reshape(-1, 70 * 35, 4).astype(np.float32)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def _fit_regime(sub_mask, lam_r, feat_cols=None):
        Fr_np = F_tr[sub_mask] if feat_cols is None else F_tr[sub_mask][:, :, feat_cols]
        Fr = torch.from_numpy(Fr_np).to(device)      # (nr, P, D)
        Yr = torch.from_numpy(Y_tr_flat[sub_mask]).to(device)
        fm = Fr.mean(dim=0, keepdim=True)
        ym = Yr.mean(dim=0, keepdim=True)
        Fp = (Fr - fm).permute(1, 0, 2).double()     # (P, nr, D)
        Yp = (Yr - ym).permute(1, 0, 2).double()     # (P, nr, 4)
        eye = torch.eye(Fp.shape[2], dtype=torch.float64, device=device).unsqueeze(0)
        xtx = torch.bmm(Fp.transpose(1, 2), Fp) + lam_r * eye
        xty = torch.bmm(Fp.transpose(1, 2), Yp)
        W = torch.linalg.solve(xtx, xty).float().cpu().numpy()
        return W, fm.cpu().numpy(), ym.cpu().numpy(), feat_cols

    # For 00 UTC (~100 samples), use only x_cur (0:4) + syn_mean (12:16) with higher ridge
    cols_00 = list(range(0, 4)) + list(range(12, 16))
    model_00 = _fit_regime(h_tr == 0, lam_r=80.0, feat_cols=cols_00)
    model_rest = _fit_regime(h_tr > 0, lam_r=lam, feat_cols=None)

    state = {
        'x_mu': x_mu, 'x_sd': x_sd, 'syn_mu': syn_mu, 'syn_sd': syn_sd,
        'model_00': model_00, 'model_rest': model_rest,
        'residual_over_xi': bool(residual_over_xi),
    }
    if device == 'cuda':
        torch.cuda.empty_cache()
    preds = {k: predict_ridge_from_state(feat_dict, m, state) for k, m in eval_masks.items()}
    return preds, state


def predict_ridge_from_state(feat_dict, mask, state):
    """Predict with a previously fitted Ridge state dictionary."""
    N_m = int(mask.sum())
    if N_m == 0:
        return np.zeros((0, 70, 35, 4), dtype=np.float32)
    Fm = _ridge_features(
        feat_dict, mask,
        state['syn_mu'], state['syn_sd'],
        state['x_mu'], state['x_sd'],
    )
    hm = feat_dict['hours_utc'][mask]
    out = np.empty((N_m, 70 * 35, 4), dtype=np.float32)
    for sub_m, mod in ((hm == 0, state['model_00']), (hm > 0, state['model_rest'])):
        if not sub_m.any():
            continue
        W, fm, ym, feat_cols = mod
        Fs = Fm[sub_m] if feat_cols is None else Fm[sub_m][:, :, feat_cols]
        Fc = Fs - fm
        out[sub_m] = np.einsum('npd,pdk->npk', Fc, W) + ym
    P = out.reshape(N_m, 70, 35, 4).astype(np.float32)
    if state.get('residual_over_xi', False):
        P = P + feat_dict['Xi'][mask]
    return P


class KaggleMetricLoss(nn.Module):
    """Differentiable physical batch RMSE/S loss matching the competition metric."""
    def __init__(self, mse_mix=0.0, scored_boost=1.0, eps=1e-6):
        super().__init__()
        self.register_buffer('scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 4))
        self.mse_mix = float(mse_mix)
        self.scored_boost = float(scored_boost)
        self.eps = float(eps)

    def forward(self, pred_phys, target_phys, hours_utc=None, sample_weight=None):
        err = (pred_phys - target_phys) / self.scale  # normalized to Kaggle S units: (B, 70, 35, 4)
        w = torch.ones((err.shape[0], 1, 1, 1), dtype=err.dtype, device=err.device)
        if hours_utc is not None and self.scored_boost != 1.0:
            is_scored = (hours_utc % 3 == 0).to(err.dtype).view(-1, 1, 1, 1)
            w = w * (1.0 + (self.scored_boost - 1.0) * is_scored)
        if sample_weight is not None:
            w = w * sample_weight.to(err.dtype).view(-1, 1, 1, 1)

        w_mean = w.mean().clamp_min(1e-6)
        mse_s = (w * (err ** 2)).mean(dim=(0, 1, 2)) / w_mean  # (4,)
        rmse_s = torch.sqrt(mse_s + self.eps).mean()
        if self.mse_mix > 0.0:
            return (1.0 - self.mse_mix) * rmse_s + self.mse_mix * mse_s.mean()
        return rmse_s


def log_experiment(csv_path, row_dict):
    """Append an experiment row cleanly to CSV."""
    import csv
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fields = [
        'name', 'split', 'score', 'score_00', 'score_03_21',
        'rh_s', 't_s', 'u_s', 'v_s',
        'bias_rh', 'bias_t', 'bias_u', 'bias_v',
        'seconds', 'notes',
    ]
    write_header = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerow({k: row_dict.get(k, '') for k in fields})


def eval_to_log_row(res, split, seconds=0.0, notes=''):
    """Convert evaluate_predictions output to a flat dict for log_experiment."""
    rs = res['rmse_s']
    b = res['bias']
    return {
        'name': res['label'],
        'split': split,
        'score': round(res['score'], 6),
        'score_00': round(res['score_00'], 6),
        'score_03_21': round(res['score_03_21'], 6),
        'rh_s': round(rs[0], 6),
        't_s': round(rs[1], 6),
        'u_s': round(rs[2], 6),
        'v_s': round(rs[3], 6),
        'bias_rh': round(b[0], 4),
        'bias_t': round(b[1], 4),
        'bias_u': round(b[2], 4),
        'bias_v': round(b[3], 4),
        'seconds': round(seconds, 1),
        'notes': notes,
    }
