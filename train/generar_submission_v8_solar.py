"""Generate submission_v8_solar.csv/.zip:
Applies physically-derived, CV-consensus hour-specific solar-solstice calibration on top of
the clean 0.52228 backbone (0.25 v8_clean + 0.53 v5+ + 0.22 4f, NO stconvgru, clean ThermoDew).

Also caches 792h test tensors for v5+ and 4f in train/v4/cache_test/ to speed up v10 assembly.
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
import torch

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(TRAIN_DIR)
sys.path.insert(0, RAIZ)
sys.path.insert(0, TRAIN_DIR)

from train.cnn_inferencia import cargar_cnn, predecir, constantes_comunes, ordenar_checkpoints, VARS
from train.modelo_v3 import cargar_modelo, predecir_desde_gfs
from train.phys_atten_3km import PhysAttenNet, build_static_tensors as build_st_phys
from train.synoptic_film_3km import SynopticFiLMNet, build_static_tensors as build_st_syn
from train.spectral_fno_3km import SpectralSynopticNet, build_static_tensors as build_st_fno
from train.v4.common import build_static_features, load_raw_data
from train.v4.features_v6 import build_static_features_v6
from train.v4.generate_submission_v4 import predict_checkpoint
from train.generar_submission_v6_tsmooth import _predict_v4_config_full_grid, _infer_net

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
DATA_DIR = os.path.join(RAIZ, 'data')
MODELS_DIR = os.path.join(RAIZ, 'models')
V4_MODELS = os.path.join(MODELS_DIR, 'v4')
CACHE_DIR = os.path.join(TRAIN_DIR, 'v4', 'cache_test')

# Physically derived consensus (dev & hold same-sign) winter-solstice hourly bias calibration:
# - RH: conservative 0.35 * min(|b_dev|, |b_hold|) (since full models already saw dry June; mean ~ +0.47%)
# - T, U, V: 0.55 * min(|b_dev|, |b_hold|) (solar declination shift at 12-18 UTC persists into Jul-Aug; 0 at night)
# Zero correction whenever dev and hold disagree in sign, and zero at 00 UTC.
HOURLY_SOLAR_CAL = {
    0:  (0.000,  0.000,  0.000,  0.000),
    3:  (0.609, -0.028,  0.010,  0.000),
    6:  (0.431,  0.000,  0.040,  0.036),
    9:  (0.238,  0.000,  0.048,  0.023),
    12: (0.350, -0.133,  0.081,  0.033),
    15: (0.917, -0.083,  0.038,  0.011),
    18: (0.564, -0.073,  0.000,  0.000),
    21: (0.249, -0.012,  0.000,  0.011),
}


def _predict_v8_clean_cohort(X_te, ts_te, st, sfeat, sfeat_v6, feat_cache):
    with open(os.path.join(TRAIN_DIR, 'v4', 'blend_config_v6.json')) as f:
        cfg = json.load(f)
    hrs = np.array([int(str(t)[-2:]) for t in ts_te])
    m00 = (hrs == 0)

    fam_preds = {}
    all_fams = sorted(set(cfg['families']) | set(cfg['families_00']))
    for fam in all_fams:
        if fam in ('resunet_v6', 'convnext_v6', 'uno_v6'):
            pats = sorted(glob.glob(os.path.join(V4_MODELS, f'{fam}_v8_full_s*.pt')))
        elif fam == 'thermodew_v6':
            pats = sorted(glob.glob(os.path.join(V4_MODELS, 'thermodew_v6_full_s*.pt')))
        else:
            pats = sorted(glob.glob(os.path.join(V4_MODELS, f'{fam}_full_s*.pt')))
        assert pats, f'Missing ckpts for {fam}'
        preds = []
        for p in pats:
            pr, lo, hi = predict_checkpoint(p, X_te, ts_te, sfeat, st, feat_cache, dev, sfeat_v6=sfeat_v6)
            preds.append(np.clip(pr, lo, hi).astype(np.float64))
            if dev == 'cuda':
                torch.cuda.empty_cache()
        fam_preds[fam] = np.mean(preds, axis=0)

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
    os.makedirs(CACHE_DIR, exist_ok=True)
    _, _, _, X_te, ts_te, st = load_raw_data(DATA_DIR)
    sfeat = build_static_features(st)
    sfeat_v6 = build_static_features_v6(st)
    feat_cache = {}

    p_v8c_path = os.path.join(CACHE_DIR, 'P_v8_clean_792h.npy')
    p_v5_path = os.path.join(CACHE_DIR, 'P_v5_plus_792h.npy')
    p_4f_path = os.path.join(CACHE_DIR, 'P_4f_792h.npy')

    if os.path.exists(p_v8c_path):
        P_v8c = np.load(p_v8c_path).astype(np.float64)
    else:
        print('1) Predicting & caching clean v8 cohort (792h)...', flush=True)
        P_v8c = _predict_v8_clean_cohort(X_te, ts_te, st, sfeat, sfeat_v6, feat_cache)
        np.save(p_v8c_path, P_v8c.astype(np.float32))

    if os.path.exists(p_v5_path):
        P_v5 = np.load(p_v5_path).astype(np.float64)
    else:
        print('2) Predicting & caching v5+ full grid (792h)...', flush=True)
        P_v5 = _predict_v4_config_full_grid(os.path.join(TRAIN_DIR, 'v4', 'blend_config_v5_plus.json'), X_te, ts_te, st, sfeat, sfeat_v6, feat_cache)
        np.save(p_v5_path, P_v5.astype(np.float32))
        if dev == 'cuda':
            torch.cuda.empty_cache()

    if os.path.exists(p_4f_path):
        P_4f = np.load(p_4f_path).astype(np.float64)
    else:
        print('3) Predicting & caching 4-Family Causal Ensemble + v3 (792h)...', flush=True)
        pesos_cnn = sorted([os.path.join(MODELS_DIR, 'ensamble', f'net_{r}_s{s}.pt') for r in ('sc', 'onehot') for s in range(6)])
        cks = [cargar_cnn(r) for r in pesos_cnn]
        _, cks = ordenar_checkpoints(pesos_cnn, cks)
        lo_cnn, hi_cnn = constantes_comunes(cks, pesos_cnn)
        P_cnn12 = np.mean([predecir(c, X_te, ts_te, recortar=False) for c in cks], axis=0)
        P_v3 = predecir_desde_gfs(cargar_modelo(os.path.join(MODELS_DIR, 'modelo_v3.pt')), X_te, ts_te, st).astype(np.float32)
        P_phys = np.mean([_infer_net(PhysAttenNet, build_st_phys, p, X_te, ts_te, st) for p in sorted(glob.glob(os.path.join(MODELS_DIR, 'physatten_final_s*.pt')))], axis=0)
        P_syn = np.mean([_infer_net(SynopticFiLMNet, build_st_syn, p, X_te, ts_te, st) for p in sorted(glob.glob(os.path.join(MODELS_DIR, 'synfilm_final_s*.pt')))], axis=0)
        P_fno = np.mean([_infer_net(SpectralSynopticNet, build_st_fno, p, X_te, ts_te, st) for p in sorted(glob.glob(os.path.join(MODELS_DIR, 'fno_final_s*.pt')))], axis=0)
        w_cnn  = np.array([0.24, 0.20, 0.18, 0.20], dtype=np.float32).reshape(1, 1, 1, 4)
        w_phys = np.array([0.16, 0.26, 0.26, 0.24], dtype=np.float32).reshape(1, 1, 1, 4)
        w_syn  = np.array([0.22, 0.22, 0.18, 0.24], dtype=np.float32).reshape(1, 1, 1, 4)
        w_fno  = np.array([0.30, 0.24, 0.30, 0.24], dtype=np.float32).reshape(1, 1, 1, 4)
        w_v3   = np.array([0.08, 0.08, 0.08, 0.08], dtype=np.float32).reshape(1, 1, 1, 4)
        P_4f = np.clip(w_cnn * P_cnn12 + w_phys * P_phys + w_syn * P_syn + w_fno * P_fno + w_v3 * P_v3, lo_cnn, hi_cnn).astype(np.float64)
        np.save(p_4f_path, P_4f.astype(np.float32))

    hrs = np.array([int(str(t)[-2:]) for t in ts_te])
    is00 = (hrs == 0)[:, None, None, None]
    P_ens = (
        np.where(is00, 0.40, 0.25) * P_v8c
        + np.where(is00, 0.60, 0.53) * P_v5
        + np.where(is00, 0.00, 0.22) * P_4f
    )

    # 4) 5h diurnal-anomaly temporal smoothing + light U/V spatial smoothing
    dts = [datetime.strptime(str(t), '%Y%m%d%H') for t in ts_te]
    pos_dt = {dt: i for i, dt in enumerate(dts)}
    diurnal = np.stack([P_ens[hrs == h].mean(0) for h in range(24)], axis=0)
    anom = P_ens - diurnal[hrs]

    P_smooth = P_ens.copy()
    ws = [0.08, 0.22, 0.40, 0.22, 0.08]
    for i, dt in enumerate(dts):
        if hrs[i] > 0 and hrs[i] % 3 == 0:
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

    # 5) Hour-specific winter-solstice solar bias calibration (strictly dev+hold consensus)
    for h, delta in HOURLY_SOLAR_CAL.items():
        mh = (hrs == h)
        if mh.any():
            for k in range(4):
                P_smooth[mh, ..., k] += delta[k]
    P_smooth[..., 0] = np.clip(P_smooth[..., 0], 0.0, 100.0)

    ref_df = pd.read_csv(os.path.join(RAIZ, 'submission_v8_cal.csv'))
    pos_t = {str(k): i for i, k in enumerate(ts_te)}
    parts = ref_df['id'].str.split('_', expand=True)
    ti, r, c = parts[0].map(pos_t).values, parts[1].astype(int).values, parts[2].astype(int).values
    arr = P_smooth[ti, r, c, :]

    sub = pd.DataFrame({'id': ref_df['id']})
    for k, v in enumerate(VARS):
        vals = np.clip(arr[:, k], 0.0, 100.0) if v == 'RH' else arr[:, k]
        sub[v] = np.round(vals, 3)

    out_csv = os.path.join(RAIZ, 'submission_v8_solar.csv')
    out_zip = os.path.join(RAIZ, 'submission_v8_solar.zip')
    sub.to_csv(out_csv, index=False)
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_csv, arcname='submission_v8_solar.csv')

    print(f'\nOK: {out_csv} (md5={hashlib.md5(open(out_csv, "rb").read()).hexdigest()[:12]})')
    print(f'OK: {out_zip}')
    print('\n=== Comparison vs submission_v8_cal.csv (0.52228) ===')
    for v in VARS:
        d = sub[v].values - ref_df[v].values
        print(f'  {v:2s}: v8_cal={ref_df[v].mean():.3f} -> v8_solar={sub[v].mean():.3f} | diff_mean={d.mean():+.4f} diff_std={d.std():.4f} max_abs={np.abs(d).max():.3f}')


if __name__ == '__main__':
    main()
