"""Phase v9b (`v9_clean`): High-SNR zero-seasonal-drift physics built from ablate_v9 findings.

What v9 proved on dev:
- WRF PDE horizontal advection -(u*df/dx + v*df/dy) + ±12h/±24h + Xi-Xi_day dropped U RMSE/S by -0.0117
  and RH RMSE/S by -0.0066 (+0.00243 overall on ThermoDewNet s0!).
- day_amp_T (max-min) had a seasonal summer->winter shift that hurt T by +0.0054..+0.0137.

So v9b keeps ALL winning zero-drift dynamics and DROPS day_amp_T/RH, adding instead:
1) Coarse 17x13 (+12 ch): X_diurnal12, X_tend24_back, X_tend24_fwd (exact timestamp-aware).
2) Fine 70x35 (+14 ch):
   - Xi - Xi_day (4 ch): exact intra-day diurnal anomaly (zero seasonal shift).
   - Xi_diurnal12 for (RH, T, U, V) (4 ch): fine 12h diurnal cycle amplitude.
   - Exact WRF PDE horizontal advection -(u*df/dx + v*df/dy) for (RH, T, U, V) (4 ch).
   - Bicubic minus bilinear GFS curvature for (T, RH) (2 ch): sub-grid synoptic curvature!
"""
import numpy as np

from train.v4.common import build_temporal_indices, interp_gfs_to_wrf
from train.v4.features_v8 import assemble_features_v8
from train.v4.features_v9 import _compute_gfs_pde_advection


def assemble_features_v9b(
    X_raw,
    times,
    static_info,
    st,
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    limite=None,
    causal_mode=False,
    compact_feats=True,
):
    """Assemble v9b (`v9_clean`) features without seasonal-drift day_amp_T."""
    base = assemble_features_v8(
        X_raw, times, static_info, st,
        offsets=offsets, limite=limite, causal_mode=causal_mode,
        compact_feats=compact_feats, intra_day=False,
    )
    Xi = base['Xi']
    Xi_day = base['Xi_day']

    long_offs = (-24, -12, 12, 24)
    ti_long = build_temporal_indices(times, offsets=long_offs, limite=limite)
    widx = ti_long['win_idx']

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

    coarse_v9b = np.concatenate([
        base['coarse'],
        X_diur12.astype(np.float32),
        X_t24_b.astype(np.float32),
        X_t24_f.astype(np.float32),
    ], axis=1).astype(np.float32)

    # Fine intra-day anomaly (4 ch)
    xi_anom = (Xi - Xi_day).astype(np.float32)

    # Fine 12h diurnal cycle for all 4 variables (4 ch)
    Xi_m12 = Xi[widx[:, 1]]
    Xi_p12 = Xi[widx[:, 2]]
    if causal_mode:
        xi_diur12 = (Xi - Xi_m12).astype(np.float32)
    else:
        xi_diur12 = (Xi - 0.5 * (Xi_m12 + Xi_p12)).astype(np.float32)

    # Exact WRF PDE horizontal advection -(u*df/dx + v*df/dy) (4 ch)
    pde_adv = _compute_gfs_pde_advection(X_raw, st)

    # Bicubic minus bilinear synoptic curvature on RH & T (2 ch)
    Xi_cub_rt = interp_gfs_to_wrf(X_raw[..., :2], st, order=3)
    curv_rt = (Xi_cub_rt - Xi[..., :2]).astype(np.float32)

    extra_fine = np.concatenate([
        xi_anom,      # 4 ch
        xi_diur12,    # 4 ch
        pde_adv,      # 4 ch
        curv_rt,      # 2 ch
    ], axis=-1).transpose(0, 3, 1, 2).astype(np.float32)

    fine_v9b = np.concatenate([base['fine_dyn'], extra_fine], axis=1).astype(np.float32)

    out = dict(base)
    out['coarse'] = coarse_v9b
    out['fine_dyn'] = fine_v9b
    return out
