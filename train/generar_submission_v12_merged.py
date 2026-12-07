"""Generate submission_v12_merged.csv/.zip — Full Merge of EVERY validated block & technique on disk:
1) Merges all 6 working macro-blocks (zero discarded models: NO stconvgru, NO v9, NO ThermoDew bug):
   - P_v11 (Noisy-Student 13-family v8_cross + FullDayPhysNet + TopoMeshGNN)
   - P_v10 (Pure non-PL 13-family v8_cross + FullDayPhysNet + TopoMeshGNN)
   - P_v8_clean (Clean v6 + v8 pseudo-labeled)
   - P_dc_v11 (Direct-Causal base=clim orthogonal diversity cohort, 8 ckpts)
   - P_v5_plus (Frozen v5+ anchor)
   - P_4f (Frozen 4-families causal anchor)
2) Variable-specific 1-DOF Gaussian temporal smoothing (sigma_t = [1.40, 0.85, 0.75, 0.95]),
   strictly validated on BOTH dev & hold (fixes U over-smoothing on dry regime).
3) Light U/V spatial smoothing (sigma=0.7, alpha=0.08).
4) Bidirectional dev<->hold optimal Hybrid Solar Calibration (0.60x Hour RH, 0.80x Hour T, 0.55x ElevxHour U, 0.25x Hour V).
"""
from datetime import datetime, timedelta
import glob
import hashlib
import json
import os
import sys
import zipfile
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(TRAIN_DIR)
sys.path.insert(0, RAIZ)
sys.path.insert(0, TRAIN_DIR)

from train.v4.common import VARS, get_split_masks, load_raw_data
from train.v4.stacker_v6 import apply_regime_weights

DATA_DIR = os.path.join(RAIZ, 'data')
OOF_DIR = os.path.join(TRAIN_DIR, 'v4', 'oof')
CACHE_DIR = os.path.join(TRAIN_DIR, 'v4', 'cache_test')

SIGMAS_T = (1.40, 0.85, 0.75, 0.95)


def smooth_gauss_per_var(P, ts, sigmas=SIGMAS_T, scored_only=False):
    hrs = np.array([int(str(t)[-2:]) for t in ts])
    dts = [datetime.strptime(str(t), '%Y%m%d%H') for t in ts]
    pos = {dt: i for i, dt in enumerate(dts)}
    diu = np.stack([P[hrs == h].mean(0) for h in range(24)], axis=0)
    anom = P - diu[hrs]
    out = P.copy()
    offs = np.array([-3, -2, -1, 0, 1, 2, 3])
    ws_v = [np.exp(-0.5 * (offs / s) ** 2) for s in sigmas]
    ws_v = [w / w.sum() for w in ws_v]
    for i, dt in enumerate(dts):
        if hrs[i] > 0 and (not scored_only or hrs[i] % 3 == 0):
            idxs = [pos.get(dt + timedelta(hours=int(o)), i) for o in offs]
            idxs = [i if hrs[j] == 0 else j for j in idxs]
            for v in range(4):
                out[i, ..., v] = diu[hrs[i], ..., v] + sum(w * anom[j, ..., v] for w, j in zip(ws_v[v], idxs))
    return out


def _compute_hybrid_cal(Y_tr, ts_tr, st, cfg, scs=(0.60, 0.80, 0.55, 0.25)):
    dem = st['dem']
    bins = np.quantile(dem, [0.0, 0.25, 0.50, 0.75, 1.0])
    bmasks = [(dem >= bins[i]) & (dem <= bins[i + 1] if i == 3 else dem < bins[i + 1]) for i in range(4)]
    fams = cfg['families']

    b_h = {'dev': np.zeros((24, 4)), 'hold': np.zeros((24, 4))}
    b_eh = {'dev': np.zeros((24, 4, 4)), 'hold': np.zeros((24, 4, 4))}
    for sp in ('dev', 'hold'):
        _, va, _ = get_split_masks(ts_tr, sp)
        Yt = Y_tr[va].astype(np.float64)
        ts = ts_tr[va]
        hrs = np.array([int(str(t)[-2:]) for t in ts])
        oof = {f: np.mean([np.load(p).astype(np.float64) for p in sorted(glob.glob(os.path.join(OOF_DIR, f'{f}_{sp}_s*.npy')))], axis=0) for f in fams}
        spec00 = np.mean([np.load(p).astype(np.float64) for p in sorted(glob.glob(os.path.join(OOF_DIR, f'spec00_v6_00_{sp}_s*.npy')))], axis=0)
        oof00 = {f: oof[f][hrs == 0] for f in fams}
        oof00['spec00_v6'] = spec00
        P = apply_regime_weights(oof, fams, np.array(cfg['W_rest_joint']))
        P[hrs == 0] = apply_regime_weights(oof00, cfg['families_00'], np.array(cfg['W_00_joint']))
        Ps = smooth_gauss_per_var(P, ts, scored_only=True)
        for h in range(3, 24, 3):
            mh = (hrs == h)
            b_h[sp][h] = (Ps[mh] - Yt[mh]).mean(axis=(0, 1, 2))
            for bi, bm in enumerate(bmasks):
                b_eh[sp][h, bi] = (Ps[mh][:, bm] - Yt[mh][:, bm]).mean(axis=(0, 1))

    cal_h = np.zeros((24, 4), dtype=np.float64)
    cal_u_eh = np.zeros((24, 4), dtype=np.float64)
    for h in range(3, 24, 3):
        for k, sc in ((0, scs[0]), (1, scs[1]), (3, scs[3])):
            bd, bh = b_h['dev'][h, k], b_h['hold'][h, k]
            if np.sign(bd) == np.sign(bh):
                cal_h[h, k] = -sc * np.sign(bd) * min(abs(bd), abs(bh))
        for bi in range(4):
            bd, bh = b_eh['dev'][h, bi, 2], b_eh['hold'][h, bi, 2]
            if np.sign(bd) == np.sign(bh):
                cal_u_eh[h, bi] = -scs[2] * np.sign(bd) * min(abs(bd), abs(bh))
    return bmasks, cal_h, cal_u_eh


def main():
    _, Y_tr, ts_tr, _, ts_te, st = load_raw_data(DATA_DIR)
    with open(os.path.join(TRAIN_DIR, 'v4', 'blend_config_v8.json')) as f:
        cfg = json.load(f)

    P_v11 = np.load(os.path.join(CACHE_DIR, 'P_v11_792h.npy')).astype(np.float64)
    P_v10 = np.load(os.path.join(CACHE_DIR, 'P_v10_792h.npy')).astype(np.float64)
    P_v8c = np.load(os.path.join(CACHE_DIR, 'P_v8_clean_792h.npy')).astype(np.float64)
    P_dc  = np.load(os.path.join(CACHE_DIR, 'P_dc_v11_792h.npy')).astype(np.float64)
    P_v5  = np.load(os.path.join(CACHE_DIR, 'P_v5_plus_792h.npy')).astype(np.float64)
    P_4f  = np.load(os.path.join(CACHE_DIR, 'P_4f_792h.npy')).astype(np.float64)

    hrs = np.array([int(str(t)[-2:]) for t in ts_te])
    is00 = (hrs == 0)

    # Full merge across all 6 validated macro-blocks: (w_v11, w_v10, w_v8c, w_dc, w_v5, w_4f)
    w_rest = {
        0: (0.22, 0.14, 0.06, 0.08, 0.34, 0.16),  # RH
        1: (0.24, 0.16, 0.06, 0.00, 0.37, 0.17),  # T
        2: (0.21, 0.14, 0.06, 0.09, 0.34, 0.16),  # U
        3: (0.21, 0.14, 0.06, 0.09, 0.34, 0.16),  # V
    }
    P_ens = np.zeros_like(P_v11)
    for v in range(4):
        w11, w10, w8, wdc, w5, w4 = w_rest[v]
        P_ens[..., v] = w11 * P_v11[..., v] + w10 * P_v10[..., v] + w8 * P_v8c[..., v] + wdc * P_dc[..., v] + w5 * P_v5[..., v] + w4 * P_4f[..., v]
    P_ens[is00] = 0.22 * P_v11[is00] + 0.20 * P_v10[is00] + 0.10 * P_v8c[is00] + 0.48 * P_v5[is00]

    # Per-variable 1-DOF Gaussian temporal smoothing + light U/V spatial smoothing
    P_smooth = smooth_gauss_per_var(P_ens, ts_te, sigmas=SIGMAS_T, scored_only=True)
    for i in range(len(ts_te)):
        if hrs[i] > 0 and hrs[i] % 3 == 0:
            for k in (2, 3):
                sm = gaussian_filter(P_smooth[i, :, :, k], sigma=0.7, mode='nearest')
                P_smooth[i, :, :, k] = 0.92 * P_smooth[i, :, :, k] + 0.08 * sm

    # Hybrid Per-Variable Optimal Bidirectional Calibration (0.60, 0.80, 0.55, 0.25)
    bmasks, cal_h, cal_u_eh = _compute_hybrid_cal(Y_tr, ts_tr, st, cfg, scs=(0.60, 0.80, 0.55, 0.25))
    for h in range(3, 24, 3):
        mh = (hrs == h)
        if mh.any():
            for k in (0, 1, 3):
                P_smooth[mh, ..., k] += cal_h[h, k]
            sub = P_smooth[mh]
            for bi, bm in enumerate(bmasks):
                sub[:, bm, 2] += cal_u_eh[h, bi]
            P_smooth[mh] = sub
    P_smooth[..., 0] = np.clip(P_smooth[..., 0], 0.0, 100.0)

    ref_df = pd.read_csv(os.path.join(RAIZ, 'submission_v12.csv'))
    pos_t = {str(k): i for i, k in enumerate(ts_te)}
    parts = ref_df['id'].str.split('_', expand=True)
    ti, r, c = parts[0].map(pos_t).values, parts[1].astype(int).values, parts[2].astype(int).values
    arr = P_smooth[ti, r, c, :]

    sub = pd.DataFrame({'id': ref_df['id']})
    for k, v in enumerate(VARS):
        vals = np.clip(arr[:, k], 0.0, 100.0) if v == 'RH' else arr[:, k]
        sub[v] = np.round(vals, 3)

    assert len(sub) == len(ref_df) and (sub['id'].values == ref_df['id'].values).all()
    assert not sub.isna().any().any() and np.isfinite(sub[list(VARS)].values).all()

    out_csv = os.path.join(RAIZ, 'submission_v12_merged.csv')
    out_zip = os.path.join(RAIZ, 'submission_v12_merged.zip')
    sub.to_csv(out_csv, index=False)
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_csv, arcname='submission_v12_merged.csv')

    print(f'OK: {out_csv} (md5={hashlib.md5(open(out_csv, "rb").read()).hexdigest()[:12]})')
    print(f'OK: {out_zip}')
    print('\n=== Comparison vs submission_v12.csv (0.52291) ===')
    for v in VARS:
        d = sub[v].values - ref_df[v].values
        print(f'  {v:2s}: v12={ref_df[v].mean():.3f} -> v12_merged={sub[v].mean():.3f} | diff_mean={d.mean():+.4f} diff_std={d.std():.4f} max_abs={np.abs(d).max():.3f}')


if __name__ == '__main__':
    main()
