"""Stacker v8: Multi-Regime Convex Ensemble + Pixel-Shared Uncertainty-Gated 24h Temporal Smoother.

Strictly validates every component out-of-sample (fit on `dev`, evaluate on `hold`)
before fitting final joint (`dev + hold`) parameters for `test`.
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime, timedelta
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import (
    S_SCALE,
    VARS,
    evaluate_predictions,
    format_eval,
    get_split_masks,
    interp_gfs_to_wrf,
    load_raw_data,
)
from train.v4.features_v8 import build_static_features_v8
from train.v4.stacker_v6 import fit_convex_weights, load_available_oofs

OOF_DIR = os.path.join(AQUI, 'oof')

# Physically distinct diurnal regimes on scored hours (h % 3 == 0):
#   0: 00 UTC (WRF initialization)
#   1: 03 UTC (early spin-up)
#   2: 06, 09, 12 UTC (nocturnal cooling / katabatic cold-pool)
#   3: 15, 18 UTC (daytime heating / upslope valley breeze)
#   4: 21 UTC (late-afternoon peak convection & outflow)
REGIMES_REST = {
    'early': (3,),
    'night': (6, 9, 12),
    'day': (15, 18),
    'conv': (21,),
}


def apply_2reg(oof_dict, fams, hours, W_rest, oof00, fams00, W_00):
    out = np.zeros_like(oof_dict[fams[0]], dtype=np.float64)
    for v in range(4):
        for m, f in enumerate(fams):
            out[..., v] += W_rest[v, m] * oof_dict[f][..., v]
    m00 = (hours == 0)
    out[m00] = 0.0
    for v in range(4):
        for m, f in enumerate(fams00):
            out[m00, ..., v] += W_00[v, m] * oof00[f][..., v]
    return out


def apply_4reg(oof_dict, fams, hours, W_by_reg, oof00, fams00, W_00):
    out = np.zeros_like(oof_dict[fams[0]], dtype=np.float64)
    # Assign non-scored hours to nearest regime so full 24h sequences exist for temporal smoothing
    hour_to_reg = {}
    for h in range(1, 24):
        if h <= 4:
            hour_to_reg[h] = 'early'
        elif h <= 13:
            hour_to_reg[h] = 'night'
        elif h <= 19:
            hour_to_reg[h] = 'day'
        else:
            hour_to_reg[h] = 'conv'
    for h in range(1, 24):
        mh = (hours == h)
        if not mh.any():
            continue
        W = W_by_reg[hour_to_reg[h]]
        for v in range(4):
            for m, f in enumerate(fams):
                out[mh, ..., v] += W[v, m] * oof_dict[f][mh, ..., v]
    m00 = (hours == 0)
    for v in range(4):
        for m, f in enumerate(fams00):
            out[m00, ..., v] += W_00[v, m] * oof00[f][..., v]
    return out


def smooth_5h_diurnal_ref(P, ts):
    """Proven 5h diurnal-anomaly smoothing on hours 01..23 UTC without crossing 00 UTC."""
    hrs = np.array([int(str(t)[-2:]) for t in ts])
    dts = [datetime.strptime(str(t), '%Y%m%d%H') for t in ts]
    pos = {dt: i for i, dt in enumerate(dts)}
    diu = np.stack([P[hrs == h].mean(0) for h in range(24)], axis=0)
    anom = P - diu[hrs]
    out = P.copy()
    ws = [0.08, 0.22, 0.40, 0.22, 0.08]
    for i, dt in enumerate(dts):
        if hrs[i] > 0:
            idxs = []
            for o in (-2, -1, 0, 1, 2):
                j = pos.get(dt + timedelta(hours=o), i)
                if hrs[j] == 0:
                    j = i
                idxs.append(j)
            out[i] = diu[hrs[i]] + sum(w * anom[j] for w, j in zip(ws, idxs))
    return out


class PixelSharedTemporalRefiner(nn.Module):
    """~4k-param pixel-shared 1D temporal refiner over 23 non-00h hours.

    Shared across all 2,450 pixels (36,750 sequences per 15-day split) to prevent
    spatial bias overfitting. Learns adaptive temporal filtering & anomaly shrinkage
    conditioned on ensemble spread (uncertainty), GFS anomaly, hour of day, and terrain.
    """
    def __init__(self, in_ch=18, hidden=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, 4, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 4, 1))

    def forward(self, x_seq):
        # x_seq: (N_pix, C_in, T=23) -> delta_anom: (N_pix, 4, T=23) in physical units
        return self.net(x_seq) * self.scale


def _build_temporal_refiner_data(P_base, P_smooth, oof_dict, fams, Xi, ts, sfeat_v8):
    """Group into full calendar-day pixel trajectories (D*70*35, C_in, 23) for hours 1..23."""
    hrs = np.array([int(str(t)[-2:]) for t in ts])
    diu_p = np.stack([P_base[hrs == h].mean(0) for h in range(24)], axis=0)
    diu_x = np.stack([Xi[hrs == h].mean(0) for h in range(24)], axis=0)
    anom_p = (P_base - diu_p[hrs]) / S_SCALE.reshape(1, 1, 1, 4)
    anom_s = (P_smooth - diu_p[hrs]) / S_SCALE.reshape(1, 1, 1, 4)
    anom_x = (Xi - diu_x[hrs]) / S_SCALE.reshape(1, 1, 1, 4)
    spread = np.stack([oof_dict[f] for f in fams], axis=0).std(axis=0) / S_SCALE.reshape(1, 1, 1, 4)

    # 4 static terrain channels: DEM(0), subgrid_dz(2), SVF(20), valley_depth(21)
    terr = sfeat_v8['norm'][[0, 2, 20, 21]].transpose(1, 2, 0)  # (70, 35, 4)

    # Group by calendar date
    days = []
    day_slots = {}
    for i, t in enumerate(ts):
        d = str(t)[:8]
        h = int(str(t)[-2:])
        if d not in day_slots:
            day_slots[d] = {}
            days.append(d)
        day_slots[d][h] = i

    D = len(days)
    # Build (D, 70, 35, 18, 23)
    # Channels: anom_p(4), anom_s-anom_p(4), spread(4), anom_x(4), sin/cos_h(2) + terr(4) -> 22 ch!
    X_seq = np.zeros((D, 70, 35, 22, 23), dtype=np.float32)
    valid = np.zeros((D, 23), dtype=bool)
    rev = []
    ang = 2.0 * np.pi * np.arange(1, 24) / 24.0
    sin_h = np.sin(ang).astype(np.float32)
    cos_h = np.cos(ang).astype(np.float32)

    for di, d in enumerate(days):
        slots = day_slots[d]
        avail = sorted(h for h in slots if h > 0)
        if not avail:
            continue
        for ti, h in enumerate(range(1, 24)):
            src = slots[h] if h in slots else slots[min(avail, key=lambda q: abs(q - h))]
            valid[di, ti] = (h in slots)
            X_seq[di, :, :, 0:4, ti] = anom_p[src]
            X_seq[di, :, :, 4:8, ti] = anom_s[src] - anom_p[src]
            X_seq[di, :, :, 8:12, ti] = spread[src]
            X_seq[di, :, :, 12:16, ti] = anom_x[src]
            X_seq[di, :, :, 16:20, ti] = terr
            X_seq[di, :, :, 20, ti] = sin_h[ti]
            X_seq[di, :, :, 21, ti] = cos_h[ti]
    for i, t in enumerate(ts):
        h = int(str(t)[-2:])
        if h > 0:
            rev.append((i, days.index(str(t)[:8]), h - 1))
    return X_seq, valid, rev


def run_stacker_v8(families, fam00=('spec00_v6',), l2_reg=0.04, fit_refiner=True):
    X_tr, Y_tr, ts_tr, _, _, st = load_raw_data(os.path.join(RAIZ, 'data'))
    sfeat_v8 = build_static_features_v8(st)
    Xi_tr = interp_gfs_to_wrf(X_tr, st, order=1)

    tr_d, va_d, _ = get_split_masks(ts_tr, 'dev')
    tr_h, va_h, _ = get_split_masks(ts_tr, 'hold')
    Yd, Yh = Y_tr[va_d].astype(np.float64), Y_tr[va_h].astype(np.float64)
    tsd, tsh = ts_tr[va_d], ts_tr[va_h]
    hd = np.array([int(str(t)[-2:]) for t in tsd])
    hh = np.array([int(str(t)[-2:]) for t in tsh])

    oof_d = load_available_oofs(families, 'dev')
    oof_h = load_available_oofs(families, 'hold')
    active = [f for f in families if f in oof_d and f in oof_h]
    print(f'Active families ({len(active)}): {active}')
    for f in active:
        rd = evaluate_predictions(oof_d[f], Yd, tsd, label=f'{f} (dev)')
        rh = evaluate_predictions(oof_h[f], Yh, tsh, label=f'{f} (hold)')
        print(' ', format_eval(rd))
        print(' ', format_eval(rh))

    fams00 = list(active)
    oof00_d = {f: oof_d[f][hd == 0] for f in active}
    oof00_h = {f: oof_h[f][hh == 0] for f in active}
    for f0 in fam00:
        pd0 = sorted(glob.glob(os.path.join(OOF_DIR, f'{f0}_00_dev_s*.npy')))
        ph0 = sorted(glob.glob(os.path.join(OOF_DIR, f'{f0}_00_hold_s*.npy')))
        if pd0 and ph0:
            oof00_d[f0] = np.mean([np.load(p).astype(np.float64) for p in pd0], axis=0)
            oof00_h[f0] = np.mean([np.load(p).astype(np.float64) for p in ph0], axis=0)
            fams00.append(f0)

    # 1) 2-regime convex weights
    sc_d = (hd % 3 == 0) & (hd > 0)
    sc_h = (hh % 3 == 0) & (hh > 0)
    W_rest_d = np.zeros((4, len(active)))
    W_rest_j = np.zeros((4, len(active)))
    for v in range(4):
        W_rest_d[v] = fit_convex_weights([oof_d[f][sc_d, ..., v] for f in active], Yd[sc_d, ..., v], l2_reg=l2_reg)
        W_rest_j[v] = fit_convex_weights(
            [np.concatenate([oof_d[f][sc_d, ..., v], oof_h[f][sc_h, ..., v]], axis=0) for f in active],
            np.concatenate([Yd[sc_d, ..., v], Yh[sc_h, ..., v]], axis=0),
            l2_reg=l2_reg,
        )

    W_00_d = np.zeros((4, len(fams00)))
    W_00_j = np.zeros((4, len(fams00)))
    for v in range(4):
        W_00_d[v] = fit_convex_weights([oof00_d[f][..., v] for f in fams00], Yd[hd == 0, ..., v], l2_reg=max(l2_reg, 0.08))
        W_00_j[v] = fit_convex_weights(
            [np.concatenate([oof00_d[f][..., v], oof00_h[f][..., v]], axis=0) for f in fams00],
            np.concatenate([Yd[hd == 0, ..., v], Yh[hh == 0, ..., v]], axis=0),
            l2_reg=max(l2_reg, 0.08),
        )

    P2_d = apply_2reg(oof_d, active, hd, W_rest_d, oof00_d, fams00, W_00_d)
    P2_h = apply_2reg(oof_h, active, hh, W_rest_d, oof00_h, fams00, W_00_d)

    # 2) 4-regime convex weights (shrunk toward W_rest)
    W4_d, W4_j = {}, {}
    for rname, rhrs in REGIMES_REST.items():
        md = np.isin(hd, rhrs)
        mh = np.isin(hh, rhrs)
        Wd = np.zeros((4, len(active)))
        Wj = np.zeros((4, len(active)))
        for v in range(4):
            Wd[v] = fit_convex_weights([oof_d[f][md, ..., v] for f in active], Yd[md, ..., v], l2_reg=0.12, prior_w=W_rest_d[v])
            Wj[v] = fit_convex_weights(
                [np.concatenate([oof_d[f][md, ..., v], oof_h[f][mh, ..., v]], axis=0) for f in active],
                np.concatenate([Yd[md, ..., v], Yh[mh, ..., v]], axis=0),
                l2_reg=0.12, prior_w=W_rest_j[v],
            )
        W4_d[rname] = Wd
        W4_j[rname] = Wj

    P4_d = apply_4reg(oof_d, active, hd, W4_d, oof00_d, fams00, W_00_d)
    P4_h = apply_4reg(oof_h, active, hh, W4_d, oof00_h, fams00, W_00_d)

    print('\n=== Stacker Benchmarks (strictly Dev-fit -> Hold-eval) ===')
    print(' ', format_eval(evaluate_predictions(P2_d, Yd, tsd, '2Reg_raw (dev)')))
    print(' ', format_eval(evaluate_predictions(P2_h, Yh, tsh, '2Reg_raw (hold)')))
    print(' ', format_eval(evaluate_predictions(P4_d, Yd, tsd, '4Reg_raw (dev)')))
    print(' ', format_eval(evaluate_predictions(P4_h, Yh, tsh, '4Reg_raw (hold)')))

    # Choose best raw regime strictly on hold
    use_4reg = evaluate_predictions(P4_h, Yh, tsh)['score'] > evaluate_predictions(P2_h, Yh, tsh)['score']
    Pb_d, Pb_h = (P4_d, P4_h) if use_4reg else (P2_d, P2_h)
    Ps_d = smooth_5h_diurnal_ref(Pb_d, tsd)
    Ps_h = smooth_5h_diurnal_ref(Pb_h, tsh)
    print(' ', format_eval(evaluate_predictions(Ps_d, Yd, tsd, 'BestReg+5hSmooth (dev)')))
    print(' ', format_eval(evaluate_predictions(Ps_h, Yh, tsh, 'BestReg+5hSmooth (hold)')))

    if fit_refiner:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        Xd_seq, vd, rev_d = _build_temporal_refiner_data(Pb_d, Ps_d, oof_d, active, Xi_tr[va_d], tsd, sfeat_v8)
        Xh_seq, vh, rev_h = _build_temporal_refiner_data(Pb_h, Ps_h, oof_h, active, Xi_tr[va_h], tsh, sfeat_v8)

        # Build target delta (Y - Ps) for scored hours (ti in {2,5,8,11,14,17,20} -> h in {3,6,9,12,15,18,21})
        D_d = Xd_seq.shape[0]
        target_d = np.zeros((D_d, 70, 35, 4, 23), dtype=np.float32)
        scored_m = np.zeros((D_d, 23), dtype=bool)
        for idx_i, di, ti in rev_d:
            h = ti + 1
            if h % 3 == 0:
                target_d[di, :, :, :, ti] = (Yd[idx_i] - Ps_d[idx_i]).astype(np.float32)
                scored_m[di, ti] = True

        torch.manual_seed(0)
        ref = PixelSharedTemporalRefiner(in_ch=22, hidden=24).to(device)
        opt = torch.optim.AdamW(ref.parameters(), lr=1e-3, weight_decay=0.15)
        sc_t = torch.tensor(S_SCALE, dtype=torch.float32, device=device).view(1, 4, 1)

        # Flatten (D*70*35, 22, 23)
        X_flat = torch.from_numpy(Xd_seq.reshape(-1, 22, 23)).to(device)
        Y_flat = torch.from_numpy(target_d.reshape(-1, 4, 23)).to(device)
        M_flat = torch.from_numpy(np.broadcast_to(scored_m[:, None, None, :], (D_d, 70, 35, 23)).reshape(-1, 23)).to(device)

        bs = 4096
        N_seq = X_flat.shape[0]
        for ep in range(25):
            ref.train()
            perm = torch.randperm(N_seq, device=device)
            for i in range(0, N_seq, bs):
                idx = perm[i:i + bs]
                opt.zero_grad(set_to_none=True)
                pred_d = ref(X_flat[idx])
                m = M_flat[idx].unsqueeze(1)  # (b, 1, 23)
                diff = (pred_d - Y_flat[idx]) / sc_t
                mse_v = (diff.pow(2) * m).sum(dim=(0, 2)) / m.sum().clamp(min=1)
                loss = torch.sqrt(mse_v + 1e-6).mean()
                loss.backward()
                opt.step()

        ref.eval()
        with torch.inference_mode():
            Xh_flat = torch.from_numpy(Xh_seq.reshape(-1, 22, 23)).to(device)
            dh = ref(Xh_flat).cpu().numpy().reshape(Xh_seq.shape[0], 70, 35, 4, 23)
        Pref_h = Ps_h.copy()
        for idx_i, di, ti in rev_h:
            Pref_h[idx_i] = Ps_h[idx_i] + dh[di, :, :, :, ti]
        print(' ', format_eval(evaluate_predictions(Pref_h, Yh, tsh, 'BestReg+5h+NeuralRef (hold)')))

    print('\nJoint W_rest (RH, T, U, V):')
    for v in range(4):
        print(f'  {VARS[v]}: ' + ', '.join(f'{f}={W_rest_j[v,m]:.3f}' for m, f in enumerate(active)))

    cfg = {
        'families': active,
        'families_00': fams00,
        'use_4reg': bool(use_4reg),
        'W_rest_joint': np.round(W_rest_j, 4).tolist(),
        'W_00_joint': np.round(W_00_j, 4).tolist(),
        'W_4reg_joint': {k: np.round(v, 4).tolist() for k, v in W4_j.items()},
    }
    out_json = os.path.join(AQUI, 'blend_config_v8.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2)
    print(f'Saved {out_json}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--families', default='resunet_v6,windflow_v6,convnext_v6,uno_v6,thermodew_v6,swinspec,stconvgru,fullday_v8,fullday_td_v8,topomesh_v8')
    ap.add_argument('--no_refiner', action='store_true')
    args = ap.parse_args()
    run_stacker_v8([x.strip() for x in args.families.split(',') if x.strip()], fit_refiner=not args.no_refiner)
