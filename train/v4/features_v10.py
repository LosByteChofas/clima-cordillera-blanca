"""Phase v10: Residual-Mined Zero-Drift Wind-Thermal & Synoptic Physics on top of v9.

Strictly validated by same-sign residual error mining on BOTH dev (dry) and hold (humid) v15 OOFs:
1) Coarse 17x13 (+8 ch):
   - X_t48_back = X(t) - X(t-48h) and X_t48_fwd = X(t+48h) - X(t) (zeros in causal mode):
     2-day synoptic wave/front velocity (same-sign corr up to +0.082 RH / +0.054 U on dev & hold).
2) Fine 70x35 (+14 ch):
   - Xi_bicubic - Xi_linear (4 ch): subgrid GFS curvature (+0.084 / +0.064 RH & +0.034 / +0.017 U).
   - insol_acc3, insol_acc6, insol_lag3 (3 ch): 3h/6h accumulated & lagged topographic insolation
     modeling the 3-4h thermal inertia driving the 18-21 UTC valley breeze (+0.046 / +0.020 U).
   - heat_valley = insol_acc3 * DEM_laplacian_mid (1 ch): differential valley-vs-ridge heating (-0.038 / -0.039 RH).
   - prandtl_x, prandtl_y = insol_acc3 * (dz_dx, dz_dy) (2 ch): Prandtl anabatic/katabatic slope forcing.
   - Xi(t) - Xi(anchor00) (4 ch): exact GFS evolution since same-day 00 UTC WRF re-initialization
     (+0.026 / +0.024 U on dev & hold).
"""
import numpy as np
from scipy.ndimage import gaussian_filter

from train.v4.common import build_temporal_indices, interp_gfs_to_wrf
from train.v4.features_v8 import _solar_topographic_features
from train.v4.features_v9 import assemble_features_v9


def assemble_features_v10(
    X_raw,
    times,
    static_info,
    st,
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    limite=None,
    causal_mode=False,
    compact_feats=True,
):
    """Assemble v10 features = v9 + 48h synoptic trend + bicubic curvature + solar inertia + Prandtl forcing + 00h delta."""
    base = assemble_features_v9(
        X_raw, times, static_info, st,
        offsets=offsets, limite=limite, causal_mode=causal_mode,
        compact_feats=compact_feats,
    )
    Xi = base['Xi']

    # 1) Coarse +-48h synoptic wave/front velocity (+8 ch)
    ti48 = build_temporal_indices(times, offsets=(-48, 48), limite=limite)
    w48 = ti48['win_idx']
    X_0 = X_raw.transpose(0, 3, 1, 2)
    X_m48 = X_raw[w48[:, 0]].transpose(0, 3, 1, 2)
    X_p48 = X_raw[w48[:, 1]].transpose(0, 3, 1, 2)
    X_t48_b = (X_0 - X_m48).astype(np.float32)
    X_t48_f = np.zeros_like(X_0, dtype=np.float32) if causal_mode else (X_p48 - X_0).astype(np.float32)

    coarse_v10 = np.concatenate([base['coarse'], X_t48_b, X_t48_f], axis=1).astype(np.float32)

    # 2) Fine bicubic minus linear curvature (+4 ch)
    Xi_cub = interp_gfs_to_wrf(X_raw, st, order=3).astype(np.float32)
    cub_diff = (Xi_cub - Xi).astype(np.float32)

    # 3) Accumulated & lagged topographic solar heating + Prandtl valley/slope forcing (+6 ch)
    dem = st['dem'].astype(np.float32)
    dz_dy, dz_dx = np.gradient(dem, 3000.0)
    sol = _solar_topographic_features(times, st, dz_dx, dz_dy)  # (N, 4, 70, 35)
    insol = sol[:, 3].astype(np.float32)  # (N, 70, 35)

    ti_lag = build_temporal_indices(times, offsets=(-6, -5, -4, -3, -2, -1, 0), limite=limite)
    wl = ti_lag['win_idx']
    insol_acc3 = np.mean([insol[wl[:, k]] for k in (3, 4, 5, 6)], axis=0).astype(np.float32)
    insol_acc6 = np.mean([insol[wl[:, k]] for k in (0, 1, 2, 3, 4, 5, 6)], axis=0).astype(np.float32)
    insol_lag3 = insol[wl[:, 3]].astype(np.float32)

    lap_mid = ((dem - gaussian_filter(dem, 6.0)) / 500.0).astype(np.float32)
    heat_valley = (insol_acc3 * lap_mid[None]).astype(np.float32)
    prandtl_x = (insol_acc3 * dz_dx[None]).astype(np.float32)
    prandtl_y = (insol_acc3 * dz_dy[None]).astype(np.float32)

    # 4) Exact GFS evolution since same-day 00 UTC WRF reset (+4 ch)
    a00 = ti_lag['anchor00_idx']
    d_since00 = (Xi - Xi[a00]).astype(np.float32)

    extra_fine = np.concatenate([
        cub_diff,                       # 4 ch
        insol_acc3[..., None],          # 1 ch
        insol_acc6[..., None],          # 1 ch
        insol_lag3[..., None],          # 1 ch
        heat_valley[..., None],         # 1 ch
        prandtl_x[..., None],           # 1 ch
        prandtl_y[..., None],           # 1 ch
        d_since00,                      # 4 ch
    ], axis=-1).transpose(0, 3, 1, 2).astype(np.float32)

    fine_v10 = np.concatenate([base['fine_dyn'], extra_fine], axis=1).astype(np.float32)

    out = dict(base)
    out['coarse'] = coarse_v10
    out['fine_dyn'] = fine_v10
    return out
