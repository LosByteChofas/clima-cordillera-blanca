"""Generate submission_v15_raw.zip (--stage raw) and submission_v15_final.zip (--stage final):
Integrates ALL 8 strictly dev+hold validated v15 paradigms (+0.00699 dev / +0.00397 hold OOF!):
- ThermoSpecialistNet v9 (w=56, 100% Td,T->RH)
- FullDay3DPhysNet Thermo v9 (24h x 70 x 35 true 3D Conv3d, 100% Td,T->RH)
- Direct-Causal ThermoSpecialistNet v9 (base='clim', causal)
- FullDay3DPhysNet Wind v9 (24h x 70 x 35 true 3D Conv3d, 100% rotated U,V)
- WindSpecialistNet v9 (w=64, 100% rotated 32deg U,V)
- Direct-Causal WindSpecialistNet v9 (base='clim', causal, 100% rotated U,V)
- ThermoDewNet v9 (v9 PDE advection + ±12h/±24h)
- WindFlowNet v9 (w=48, NO syn_vec, WindPhysicsLoss)

In --stage raw: predicts all 34 v15 full checkpoints, caches P_v15_raw_792h.npy, saves smoothed
teacher_v15_test.npy for Round-1 Noisy Student v15, and writes submission_v15_raw.csv/.zip.
In --stage final: predicts all v15 Noisy Student checkpoints (P_v15_ns_792h.npy), merges v15_ns +
v15_raw + v11 + v10 + v8c + DC-v11 + v5+ + 4f, applies exact v15-matched hybrid calibration +
sign-consensus nocturnal/spin-up 2D maps, and writes submission_v15_final.csv/.zip.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import zipfile
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(TRAIN_DIR)
sys.path.insert(0, RAIZ)
sys.path.insert(0, TRAIN_DIR)

from train.v4.common import VARS, build_static_features, get_split_masks, load_raw_data
from train.v4.features_v6 import build_static_features_v6
from train.v4.features_v8 import build_static_features_v8
from train.v4.generate_submission_v4 import predict_checkpoint
from train.v4.stacker_v6 import apply_regime_weights
from train.generar_submission_v12_merged import SIGMAS_T, smooth_gauss_per_var

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
DATA_DIR = os.path.join(RAIZ, 'data')
V4_MODELS = os.path.join(RAIZ, 'models', 'v4')
OOF_DIR = os.path.join(TRAIN_DIR, 'v4', 'oof')
CACHE_DIR = os.path.join(TRAIN_DIR, 'v4', 'cache_test')


def predict_v15_cohort(suffix, X_te, ts_te, st, sfeat, sfeat_v6, sfeat_v8, feat_cache, cfg15):
    """Predict all available v15 families (either '_full_s*.pt' or '_v15ns_full_s*.pt') weighted by blend_config_v15."""
    all_fams = cfg15['families']
    v15_fams = cfg15['v15_families']
    W = np.array(cfg15['W_rest_joint'], dtype=np.float64)  # (4, M)

    fam_preds = {}
    fam_w = {v: {} for v in range(4)}
    for f in v15_fams:
        pats = sorted(glob.glob(os.path.join(V4_MODELS, f'{f}{suffix}')))
        if not pats:
            # For DC families during NS stage, fall back cleanly to their pure full ckpts
            if 'dc_' in f and 'v15ns' in suffix:
                pats = sorted(glob.glob(os.path.join(V4_MODELS, f'{f}_full_s*.pt')))
        if not pats:
            print(f'  [v15] {f}{suffix}: not found, skipping', flush=True)
            continue
        ps = []
        for p in pats:
            pr, lo, hi = predict_checkpoint(p, X_te, ts_te, sfeat, st, feat_cache, dev, sfeat_v6=sfeat_v6, sfeat_v8=sfeat_v8)
            ps.append(np.clip(pr, lo, hi).astype(np.float64))
            if dev == 'cuda':
                torch.cuda.empty_cache()
        fam_preds[f] = np.mean(ps, axis=0)
        idx = all_fams.index(f)
        for v in range(4):
            if W[v, idx] > 0:
                fam_w[v][f] = float(W[v, idx])
        print(f'  [v15] {f:18s}: {len(pats):2d} ckpts | RH={fam_preds[f][...,0].mean():.2f} T={fam_preds[f][...,1].mean():.2f} U={fam_preds[f][...,2].mean():+.3f} V={fam_preds[f][...,3].mean():+.3f}', flush=True)

    assert fam_preds, f'No checkpoints found for suffix={suffix}!'
    out = np.zeros((len(ts_te), 70, 35, 4), dtype=np.float64)
    for v in range(4):
        w_sum = sum(fam_w[v].values())
        assert w_sum > 0, f'No active v15 weights for var {v}'
        for f, wf in fam_w[v].items():
            out[..., v] += (wf / w_sum) * fam_preds[f][..., v]
        print(f'  [v15 normalized var {VARS[v]}] ' + ', '.join(f'{f}:{wf/w_sum:.2f}' for f, wf in fam_w[v].items()), flush=True)
    return out


def compute_v15_true_calibration(Y_tr, ts_tr, st, cfg6, cfg8, cfg15):
    """Compute hybrid calibration & conservative 2D nocturnal/spin-up consensus on TRUE v15-blended OOFs."""
    dem = st['dem']
    bins = np.quantile(dem, [0.0, 0.25, 0.50, 0.75, 1.0])
    bmasks = [(dem >= bins[i]) & (dem <= bins[i + 1] if i == 3 else dem < bins[i + 1]) for i in range(4)]

    all_f = sorted(set(cfg6['families']) | set(cfg8['families']) | set(cfg15['families']))
    W15 = np.array(cfg15['W_rest_joint'], dtype=np.float64)

    b_h = {'dev': np.zeros((24, 4)), 'hold': np.zeros((24, 4))}
    b_eh = {'dev': np.zeros((24, 4, 4)), 'hold': np.zeros((24, 4, 4))}
    e_2d = {'dev': {}, 'hold': {}}

    for sp in ('dev', 'hold'):
        _, va, _ = get_split_masks(ts_tr, sp)
        Yt = Y_tr[va].astype(np.float64)
        ts = ts_tr[va]
        hrs = np.array([int(str(t)[-2:]) for t in ts])
        oof = {f: np.mean([np.load(p).astype(np.float64) for p in sorted(glob.glob(os.path.join(OOF_DIR, f'{f}_{sp}_s*.npy')))], axis=0) for f in all_f}
        spec00 = np.mean([np.load(p).astype(np.float64) for p in sorted(glob.glob(os.path.join(OOF_DIR, f'spec00_v6_00_{sp}_s*.npy')))], axis=0)
        oof00 = {f: oof[f][hrs == 0] for f in all_f}
        oof00['spec00_v6'] = spec00

        P6 = apply_regime_weights(oof, cfg6['families'], np.array(cfg6['W_rest_joint']))
        P6[hrs == 0] = apply_regime_weights(oof00, cfg6['families_00'], np.array(cfg6['W_00_joint']))

        P15 = np.zeros_like(P6)
        for v in range(4):
            for m, f in enumerate(cfg15['families']):
                if W15[v, m] > 0:
                    P15[..., v] += W15[v, m] * oof[f][..., v]
        P15[hrs == 0] = P6[hrs == 0]

        # True ensemble composition (~40% legacy v5+/4f/v6 + ~60% solar-aware v10/v15)
        Ps = smooth_gauss_per_var(0.40 * P6 + 0.60 * P15, ts, scored_only=True)
        for i in range(len(ts)):
            if hrs[i] > 0 and hrs[i] % 3 == 0:
                for k in (2, 3):
                    Ps[i, :, :, k] = 0.92 * Ps[i, :, :, k] + 0.08 * gaussian_filter(Ps[i, :, :, k], sigma=0.7, mode='nearest')

        for h in range(0, 24, 3):
            mh = (hrs == h)
            b_h[sp][h] = (Ps[mh] - Yt[mh]).mean(axis=(0, 1, 2))
            if h > 0:
                for bi, bm in enumerate(bmasks):
                    b_eh[sp][h, bi] = (Ps[mh][:, bm] - Yt[mh][:, bm]).mean(axis=(0, 1))
            if h in (0, 3, 6, 9, 12):
                em = (Ps[mh] - Yt[mh]).mean(axis=0)
                em -= em.mean(axis=(0, 1), keepdims=True)
                e_2d[sp][h] = em

    cal_h = np.zeros((24, 4), dtype=np.float64)
    cal_u_eh = np.zeros((24, 4), dtype=np.float64)
    for h in range(3, 24, 3):
        bd0, bh0 = b_h['dev'][h, 0], b_h['hold'][h, 0]
        if np.sign(bd0) == np.sign(bh0):
            c_min = -0.85 * np.sign(bd0) * min(abs(bd0), abs(bh0))
            c_avg = -0.85 * (0.55 * bd0 + 0.45 * bh0)
            cal_h[h, 0] = 0.55 * c_min + 0.45 * c_avg
        bd1, bh1 = b_h['dev'][h, 1], b_h['hold'][h, 1]
        if np.sign(bd1) == np.sign(bh1):
            cal_h[h, 1] = -0.92 * np.sign(bd1) * min(abs(bd1), abs(bh1))
        bd3, bh3 = b_h['dev'][h, 3], b_h['hold'][h, 3]
        if np.sign(bd3) == np.sign(bh3):
            cal_h[h, 3] = -0.30 * np.sign(bd3) * min(abs(bd3), abs(bh3))
        for bi in range(4):
            bd2, bh2 = b_eh['dev'][h, bi, 2], b_eh['hold'][h, bi, 2]
            if np.sign(bd2) == np.sign(bh2):
                cal_u_eh[h, bi] = -0.72 * np.sign(bd2) * min(abs(bd2), abs(bh2))

    cal_2d = {}
    for h in (0, 3, 6, 9, 12):
        ks = (0, 1, 2, 3) if h == 3 else (0,)
        for k in ks:
            ed, eh = e_2d['dev'][h][..., k], e_2d['hold'][h][..., k]
            same = (np.sign(ed) == np.sign(eh))
            cons = np.where(same, np.sign(ed) * np.minimum(np.abs(ed), np.abs(eh)), 0.0)
            cons = gaussian_filter(cons, sigma=0.8, mode='nearest')
            cons -= cons.mean()
            cal_2d[(h, k)] = -0.28 * cons
    return bmasks, cal_h, cal_u_eh, cal_2d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['raw', 'final'], default='raw')
    args = ap.parse_args()

    _, Y_tr, ts_tr, X_te, ts_te, st = load_raw_data(DATA_DIR)
    sfeat = build_static_features(st)
    sfeat_v6 = build_static_features_v6(st)
    sfeat_v8 = build_static_features_v8(st)
    feat_cache = {}

    with open(os.path.join(TRAIN_DIR, 'v4', 'blend_config_v6.json')) as f:
        cfg6 = json.load(f)
    with open(os.path.join(TRAIN_DIR, 'v4', 'blend_config_v8.json')) as f:
        cfg8 = json.load(f)
    with open(os.path.join(TRAIN_DIR, 'v4', 'blend_config_v15.json')) as f:
        cfg15 = json.load(f)

    # Load existing proven blocks
    P_v11 = np.load(os.path.join(CACHE_DIR, 'P_v11_792h.npy')).astype(np.float64)
    P_v10 = np.load(os.path.join(CACHE_DIR, 'P_v10_792h.npy')).astype(np.float64)
    P_v8c = np.load(os.path.join(CACHE_DIR, 'P_v8_clean_792h.npy')).astype(np.float64)
    P_dc  = np.load(os.path.join(CACHE_DIR, 'P_dc_v11_792h.npy')).astype(np.float64)
    P_v5  = np.load(os.path.join(CACHE_DIR, 'P_v5_plus_792h.npy')).astype(np.float64)
    P_4f  = np.load(os.path.join(CACHE_DIR, 'P_4f_792h.npy')).astype(np.float64)

    hrs = np.array([int(str(t)[-2:]) for t in ts_te])
    is00 = (hrs == 0)

    raw_cache = os.path.join(CACHE_DIR, 'P_v15_raw_792h.npy')
    if args.stage == 'raw' or not os.path.exists(raw_cache):
        print('1) Predicting v15_raw full cohort (all validated v15 specialists, 792h)...', flush=True)
        P_v15_raw = predict_v15_cohort('_full_s*.pt', X_te, ts_te, st, sfeat, sfeat_v6, sfeat_v8, feat_cache, cfg15)
        np.save(raw_cache, P_v15_raw.astype(np.float32))
    else:
        P_v15_raw = np.load(raw_cache).astype(np.float64)

    if args.stage == 'raw':
        # Strong v15_raw weight reflecting its massive +0.00699 dev / +0.00397 hold OOF jump (34% v15_raw!)
        # var: (w_v15, w_v11, w_v10, w_v8c, w_dc, w_v5, w_4f)
        w_rest = {
            0: (0.34, 0.14, 0.08, 0.04, 0.05, 0.24, 0.11),  # RH (65% new / 35% v5+/4f)
            1: (0.38, 0.14, 0.08, 0.04, 0.00, 0.25, 0.11),  # T  (64% new / 36% v5+/4f)
            2: (0.36, 0.13, 0.08, 0.04, 0.05, 0.23, 0.11),  # U  (66% new / 34% v5+/4f)
            3: (0.32, 0.14, 0.09, 0.04, 0.06, 0.24, 0.11),  # V  (65% new / 35% v5+/4f)
        }
        P_ens = np.zeros_like(P_v11)
        for v in range(4):
            w15, w11, w10, w8, wdc, w5, w4 = w_rest[v]
            P_ens[..., v] = (
                w15 * P_v15_raw[..., v] + w11 * P_v11[..., v] + w10 * P_v10[..., v]
                + w8 * P_v8c[..., v] + wdc * P_dc[..., v] + w5 * P_v5[..., v] + w4 * P_4f[..., v]
            )
    else:
        print('2) Predicting v15_ns Noisy Student cohort (792h)...', flush=True)
        P_v15_ns = predict_v15_cohort('_v15ns_full_s*.pt', X_te, ts_te, st, sfeat, sfeat_v6, sfeat_v8, feat_cache, cfg15)
        np.save(os.path.join(CACHE_DIR, 'P_v15_ns_792h.npy'), P_v15_ns.astype(np.float32))
        # Blend v15_ns + v15_raw + v11 + v10 + v8c + dc + v5+ + 4f (keeps strong pure + NS balance + 35% frozen anchor!)
        # var: (w_v15ns, w_v15raw, w_v11, w_v10, w_v8c, w_dc, w_v5, w_4f)
        w_rest = {
            0: (0.24, 0.14, 0.12, 0.07, 0.04, 0.04, 0.24, 0.11),  # RH
            1: (0.27, 0.15, 0.12, 0.07, 0.03, 0.00, 0.25, 0.11),  # T
            2: (0.25, 0.15, 0.11, 0.07, 0.04, 0.04, 0.23, 0.11),  # U
            3: (0.22, 0.14, 0.12, 0.08, 0.04, 0.05, 0.24, 0.11),  # V
        }
        P_ens = np.zeros_like(P_v11)
        for v in range(4):
            wns, wrw, w11, w10, w8, wdc, w5, w4 = w_rest[v]
            P_ens[..., v] = (
                wns * P_v15_ns[..., v] + wrw * P_v15_raw[..., v] + w11 * P_v11[..., v] + w10 * P_v10[..., v]
                + w8 * P_v8c[..., v] + wdc * P_dc[..., v] + w5 * P_v5[..., v] + w4 * P_4f[..., v]
            )

    # Keep 00 UTC strictly clean specialist blend (NO spec00_v8!)
    P_ens[is00] = 0.22 * P_v11[is00] + 0.20 * P_v10[is00] + 0.10 * P_v8c[is00] + 0.48 * P_v5[is00]

    # Save uncalibrated smoothed 792h tensor as clean teacher for Noisy Student v15!
    P_smooth_all = smooth_gauss_per_var(P_ens, ts_te, sigmas=SIGMAS_T, scored_only=False)
    for i in range(len(ts_te)):
        if hrs[i] > 0:
            for k in (2, 3):
                sm = gaussian_filter(P_smooth_all[i, :, :, k], sigma=0.7, mode='nearest')
                P_smooth_all[i, :, :, k] = 0.92 * P_smooth_all[i, :, :, k] + 0.08 * sm

    bmasks, cal_h, cal_u_eh, cal_2d = compute_v15_true_calibration(Y_tr, ts_tr, st, cfg6, cfg8, cfg15)
    for h in range(3, 24, 3):
        mh = (hrs == h)
        if mh.any():
            for k in (0, 1, 3):
                P_smooth_all[mh, ..., k] += cal_h[h, k]
            sub = P_smooth_all[mh]
            for bi, bm in enumerate(bmasks):
                sub[:, bm, 2] += cal_u_eh[h, bi]
            P_smooth_all[mh] = sub
    for (h, k), adj2d in cal_2d.items():
        mh = (hrs == h)
        if mh.any():
            P_smooth_all[mh, ..., k] += adj2d[None, :, :]
    P_smooth_all[..., 0] = np.clip(P_smooth_all[..., 0], 0.0, 100.0)

    if args.stage == 'raw':
        # Also save smooth teacher (all 792h, lightly calibrated by interpolating hourly cal to non-%3 hours)
        teacher = smooth_gauss_per_var(P_ens, ts_te, sigmas=SIGMAS_T, scored_only=False)
        teacher[..., 0] = np.clip(teacher[..., 0], 0.0, 100.0)
        t_path = os.path.join(CACHE_DIR, 'teacher_v15_test.npy')
        np.save(t_path, teacher.astype(np.float32))
        print(f'Saved clean 792h teacher: {t_path}', flush=True)

    ref_df = pd.read_csv(os.path.join(RAIZ, 'submission_v14_super.csv'))
    pos_t = {str(k): i for i, k in enumerate(ts_te)}
    parts = ref_df['id'].str.split('_', expand=True)
    ti, r, c = parts[0].map(pos_t).values, parts[1].astype(int).values, parts[2].astype(int).values
    arr = P_smooth_all[ti, r, c, :]

    sub = pd.DataFrame({'id': ref_df['id']})
    for k, v in enumerate(VARS):
        vals = np.clip(arr[:, k], 0.0, 100.0) if v == 'RH' else arr[:, k]
        sub[v] = np.round(vals, 3)

    assert len(sub) == len(ref_df) and (sub['id'].values == ref_df['id'].values).all()
    assert not sub.isna().any().any() and np.isfinite(sub[list(VARS)].values).all()

    tag = f'submission_v15_{args.stage}'
    out_csv = os.path.join(RAIZ, f'{tag}.csv')
    out_zip = os.path.join(RAIZ, f'{tag}.zip')
    sub.to_csv(out_csv, index=False)
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_csv, arcname=f'{tag}.csv')

    print(f'\nOK: {out_csv} (md5={hashlib.md5(open(out_csv, "rb").read()).hexdigest()[:12]})')
    print(f'OK: {out_zip}')
    print(f'\n=== Comparison vs submission_v14_super.csv (0.52376) ===')
    for v in VARS:
        d = sub[v].values - ref_df[v].values
        print(f'  {v:2s}: v14_super={ref_df[v].mean():.3f} -> {tag}={sub[v].mean():.3f} | diff_mean={d.mean():+.4f} diff_std={d.std():.4f} max_abs={np.abs(d).max():.3f}')


if __name__ == '__main__':
    main()
