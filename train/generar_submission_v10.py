"""Generate submission_v10.csv/.zip using the 13-family Multi-Paradigm v10 cohort
(v6 + FullDayPhysNet-v8 + FullDayPhysNet-TD-v8 + TopoMeshGNN-v8 + ThermoDew-v8 + ConvNeXt-v8 + UNO-v8 + ResUNet-v8)
+ cached v5+ anchor + cached 4-families anchor + 5h diurnal-anomaly smoothing + light U/V spatial smoothing
+ CV-consensus winter-solstice hourly solar calibration.
"""
import argparse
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
import torch

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(TRAIN_DIR)
sys.path.insert(0, RAIZ)
sys.path.insert(0, TRAIN_DIR)

from train.v4.common import VARS, build_static_features, load_raw_data
from train.v4.features_v6 import build_static_features_v6
from train.v4.features_v8 import build_static_features_v8
from train.v4.generate_submission_v4 import predict_checkpoint

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
DATA_DIR = os.path.join(RAIZ, 'data')
V4_MODELS = os.path.join(RAIZ, 'models', 'v4')
CACHE_DIR = os.path.join(TRAIN_DIR, 'v4', 'cache_test')

# Consensus hourly solar-solstice calibration for the 13-family v10 + v5+ + 4f blend
# (derived from dev & hold same-sign agreement: 0.35x RH, 0.55x T/U/V; weighted blend with v8_solar for v5+/4f share)
HOURLY_SOLAR_CAL_V10 = {
    0:  (0.000,  0.000,  0.000,  0.000),
    3:  (0.570, -0.016,  0.010,  0.000),
    6:  (0.400,  0.000,  0.040,  0.035),
    9:  (0.190,  0.000,  0.048,  0.024),
    12: (0.295, -0.121,  0.081,  0.036),
    15: (0.860, -0.070,  0.036,  0.011),
    18: (0.500, -0.060,  0.000,  0.000),
    21: (0.170, -0.006,  0.000,  0.011),
}


def _predict_v10_cohort(X_te, ts_te, st, sfeat, sfeat_v6, sfeat_v8, feat_cache, use_v8_pl=True):
    with open(os.path.join(TRAIN_DIR, 'v4', 'blend_config_v8.json')) as f:
        cfg = json.load(f)
    hrs = np.array([int(str(t)[-2:]) for t in ts_te])
    m00 = (hrs == 0)

    fam_preds = {}
    all_fams = sorted(set(cfg['families']) | set(cfg['families_00']))
    for fam in all_fams:
        if use_v8_pl and fam in ('resunet_v6', 'convnext_v6', 'uno_v6'):
            # Clean pseudo-labeled v8 checkpoints (unaffected by ThermoDew scale bug)
            pats = sorted(glob.glob(os.path.join(V4_MODELS, f'{fam}_v8_full_s*.pt')))
        else:
            pats = sorted(glob.glob(os.path.join(V4_MODELS, f'{fam}_full_s*.pt')))
        assert pats, f'Missing full checkpoints for {fam} in {V4_MODELS}'
        preds = []
        for p in pats:
            pr, lo, hi = predict_checkpoint(p, X_te, ts_te, sfeat, st, feat_cache, dev, sfeat_v6=sfeat_v6, sfeat_v8=sfeat_v8)
            pr_c = np.clip(pr, lo, hi).astype(np.float64)
            preds.append(pr_c)
            if dev == 'cuda':
                torch.cuda.empty_cache()
        fam_preds[fam] = np.mean(preds, axis=0)
        print(f'  [v10] {fam:15s}: {len(pats):2d} ckpts | RH={fam_preds[fam][...,0].mean():.2f} T={fam_preds[fam][...,1].mean():.2f}', flush=True)

    out = np.zeros((len(ts_te), 70, 35, 4), dtype=np.float64)
    for v in range(4):
        for m, f in enumerate(cfg['families']):
            out[..., v] += cfg['W_rest_joint'][v][m] * fam_preds[f][..., v]
    out[m00] = 0.0
    for v in range(4):
        for m, f in enumerate(cfg['families_00']):
            pr_00 = fam_preds[f] if f in ('spec00', 'spec00_v6') else fam_preds[f][m00]
            out[m00, ..., v] += cfg['W_00_joint'][v][m] * pr_00[..., v]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--w_v10', type=float, default=0.35)
    ap.add_argument('--w_v5', type=float, default=0.45)
    ap.add_argument('--w_4f', type=float, default=0.20)
    ap.add_argument('--out_name', default='submission_v10')
    ap.add_argument('--recompute_v10', action='store_true')
    args = ap.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)
    _, _, _, X_te, ts_te, st = load_raw_data(DATA_DIR)
    sfeat = build_static_features(st)
    sfeat_v6 = build_static_features_v6(st)
    sfeat_v8 = build_static_features_v8(st)
    feat_cache = {}

    p_v10_path = os.path.join(CACHE_DIR, 'P_v10_792h.npy')
    p_v5_path = os.path.join(CACHE_DIR, 'P_v5_plus_792h.npy')
    p_4f_path = os.path.join(CACHE_DIR, 'P_4f_792h.npy')
    assert os.path.exists(p_v5_path) and os.path.exists(p_4f_path), 'Run generar_submission_v8_solar.py first to populate v5+/4f cache.'

    if os.path.exists(p_v10_path) and not args.recompute_v10:
        print(f'1) Loading cached v10 cohort: {p_v10_path}', flush=True)
        P_v10 = np.load(p_v10_path).astype(np.float64)
    else:
        print('1) Predicting 13-family Multi-Paradigm v10 cohort (792h)...', flush=True)
        P_v10 = _predict_v10_cohort(X_te, ts_te, st, sfeat, sfeat_v6, sfeat_v8, feat_cache, use_v8_pl=True)
        np.save(p_v10_path, P_v10.astype(np.float32))

    P_v5 = np.load(p_v5_path).astype(np.float64)
    P_4f = np.load(p_4f_path).astype(np.float64)

    hrs = np.array([int(str(t)[-2:]) for t in ts_te])
    is00 = (hrs == 0)[:, None, None, None]
    P_ens = (
        np.where(is00, 0.45, args.w_v10) * P_v10
        + np.where(is00, 0.55, args.w_v5) * P_v5
        + np.where(is00, 0.00, args.w_4f) * P_4f
    )

    # 2) 5h diurnal-anomaly temporal smoothing + light U/V spatial smoothing
    dts = [datetime.strptime(str(t), '%Y%m%d%H') for t in ts_te]
    pos_dt = {dt: i for i, dt in enumerate(dts)}
    diurnal = np.stack([P_ens[hrs == h].mean(0) for h in range(24)], axis=0)
    anom = P_ens - diurnal[hrs]

    P_smooth = P_ens.copy()
    ws = [0.08, 0.22, 0.40, 0.22, 0.08]
    for i, dt in enumerate(dts):
        if hrs[i] > 0:
            idxs = []
            for o in (-2, -1, 0, 1, 2):
                j = pos_dt.get(dt + timedelta(hours=o), i)
                if hrs[j] == 0:
                    j = i
                idxs.append(j)
            P_smooth[i] = diurnal[hrs[i]] + sum(w * anom[j] for w, j in zip(ws, idxs))
            for k in (2, 3):
                sm = gaussian_filter(P_smooth[i, :, :, k], sigma=0.7, mode='nearest')
                P_smooth[i, :, :, k] = 0.92 * P_smooth[i, :, :, k] + 0.08 * sm

    # 3) Save uncalibrated 792h smoothed tensor as clean teacher for Noisy Student (v11)
    P_teacher = P_smooth.copy()
    P_teacher[..., 0] = np.clip(P_teacher[..., 0], 0.0, 100.0)
    np.save(os.path.join(TRAIN_DIR, 'v4', 'teacher_v10_test.npy'), P_teacher.astype(np.float32))

    # 4) Hour-specific winter-solstice solar bias calibration
    for h, delta in HOURLY_SOLAR_CAL_V10.items():
        mh = (hrs == h)
        if mh.any():
            for k in range(4):
                P_smooth[mh, ..., k] += delta[k]
    P_smooth[..., 0] = np.clip(P_smooth[..., 0], 0.0, 100.0)

    ref_df = pd.read_csv(os.path.join(RAIZ, 'submission_v8_solar.csv'))
    pos_t = {str(k): i for i, k in enumerate(ts_te)}
    parts = ref_df['id'].str.split('_', expand=True)
    ti, r, c = parts[0].map(pos_t).values, parts[1].astype(int).values, parts[2].astype(int).values
    arr = P_smooth[ti, r, c, :]

    sub = pd.DataFrame({'id': ref_df['id']})
    for k, v in enumerate(VARS):
        vals = np.clip(arr[:, k], 0.0, 100.0) if v == 'RH' else arr[:, k]
        sub[v] = np.round(vals, 3)

    out_csv = os.path.join(RAIZ, f'{args.out_name}.csv')
    out_zip = os.path.join(RAIZ, f'{args.out_name}.zip')
    sub.to_csv(out_csv, index=False)
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_csv, arcname=f'{args.out_name}.csv')

    print(f'\nOK: {out_csv} (md5={hashlib.md5(open(out_csv, "rb").read()).hexdigest()[:12]})')
    print(f'OK: {out_zip}')
    print('\n=== Comparison vs submission_v8_solar.csv (0.52245) ===')
    for v in VARS:
        d = sub[v].values - ref_df[v].values
        print(f'  {v:2s}: v8_solar={ref_df[v].mean():.3f} -> {args.out_name}={sub[v].mean():.3f} | diff_mean={d.mean():+.4f} diff_std={d.std():.4f} max_abs={np.abs(d).max():.3f}')


if __name__ == '__main__':
    main()
