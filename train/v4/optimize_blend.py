"""Step 5: Out-of-fold convex per-variable ensemble weight optimization & strict dev -> hold validation."""
import argparse
import glob
import json
import os
import sys
import numpy as np
from scipy.optimize import minimize

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import (
    S_SCALE,
    VARS,
    evaluate_predictions,
    format_eval,
    get_split_masks,
    load_raw_data,
)

OOF_DIR = os.path.join(AQUI, 'oof')


def load_family_oofs(families, split):
    """Load and average seeds for each family on `split`.

    Each family entry can match `{fam}_{split}_s*.npy` or `{fam}_{split}.npy`.
    For `00 UTC` specialists `{fam}_00_{split}_s*.npy`, returns (n_00, 70, 35, 4) or expands if needed.
    """
    loaded = {}
    for fam in families:
        pat_seeds = sorted(glob.glob(os.path.join(OOF_DIR, f'{fam}_{split}_s*.npy')))
        single = os.path.join(OOF_DIR, f'{fam}_{split}.npy')
        if pat_seeds:
            arrs = [np.load(p).astype(np.float64) for p in pat_seeds]
            loaded[fam] = np.mean(arrs, axis=0)
        elif os.path.exists(single):
            loaded[fam] = np.load(single).astype(np.float64)
        else:
            raise FileNotFoundError(f'Missing OOF files for family={fam}, split={split}')
    return loaded


def fit_convex_weights_var(preds_list, y_true_v, l2_reg=0.05):
    """Fit convex weights w >= 0, sum(w)=1 minimizing MSE in error-Gram space + scale-invariant L2."""
    M = len(preds_list)
    if M == 1:
        return np.array([1.0], dtype=np.float64)
    y = y_true_v.ravel()
    E = np.stack([p.ravel() - y for p in preds_list], axis=0)  # (M, Npix) residuals
    C = (E @ E.T) / float(y.size)
    l2_scaled = float(l2_reg * max(float(np.mean(np.diag(C))), 1e-6))
    w_unif = np.full(M, 1.0 / M)

    def obj(w):
        return float(w @ C @ w + l2_scaled * np.sum((w - w_unif) ** 2))

    def jac(w):
        return 2.0 * (C @ w) + 2.0 * l2_scaled * (w - w_unif)

    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0, 'jac': lambda w: np.ones(M)})
    bounds = [(0.0, 1.0)] * M
    res = minimize(obj, w_unif, jac=jac, method='SLSQP', bounds=bounds, constraints=cons, options={'ftol': 1e-12})
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def apply_var_weights(preds_dict, fam_order, weights_4xM):
    """Combine (N, 70, 35, 4) arrays using per-variable weights shape (4, M)."""
    first = preds_dict[fam_order[0]]
    out = np.zeros_like(first, dtype=np.float64)
    for v in range(4):
        for m, fam in enumerate(fam_order):
            out[:, :, :, v] += weights_4xM[v, m] * preds_dict[fam][:, :, :, v]
    return out


def optimize_and_validate(families, fam_00=None, l2_reg=0.02, save_json=True, out_json=None):
    _, Y_tr, ts_tr, _, _, _ = load_raw_data(os.path.join(RAIZ, 'data'))
    tr_d, va_d, _ = get_split_masks(ts_tr, 'dev')
    tr_h, va_h, _ = get_split_masks(ts_tr, 'hold')
    lo_d, hi_d = Y_tr[tr_d].min(axis=(0, 1, 2)), Y_tr[tr_d].max(axis=(0, 1, 2))
    lo_h, hi_h = Y_tr[tr_h].min(axis=(0, 1, 2)), Y_tr[tr_h].max(axis=(0, 1, 2))

    oof_dev = load_family_oofs(families, 'dev')
    oof_hold = load_family_oofs(families, 'hold')

    print('\n=== Individual Family OOF Scores ===')
    for fam in families:
        r_d = evaluate_predictions(np.clip(oof_dev[fam], lo_d, hi_d), Y_tr[va_d], ts_tr[va_d], label=f'{fam} (dev)')
        r_h = evaluate_predictions(np.clip(oof_hold[fam], lo_h, hi_h), Y_tr[va_h], ts_tr[va_h], label=f'{fam} (hold)')
        print(format_eval(r_d))
        print(format_eval(r_h))

    # Equal-weight baseline across all families
    unif_w = np.full((4, len(families)), 1.0 / len(families), dtype=np.float64)
    eq_dev = apply_var_weights(oof_dev, families, unif_w)
    eq_hold = apply_var_weights(oof_hold, families, unif_w)
    print('\n=== Uniform Ensemble ===')
    print(format_eval(evaluate_predictions(np.clip(eq_dev, lo_d, hi_d), Y_tr[va_d], ts_tr[va_d], label='Uniform (dev)')))
    r_eq_h = evaluate_predictions(np.clip(eq_hold, lo_h, hi_h), Y_tr[va_h], ts_tr[va_h], label='Uniform (hold)')
    print(format_eval(r_eq_h))

    # Fit per-variable weights on dev scored hours
    h_dev = np.array([int(str(t)[-2:]) for t in ts_tr[va_d]])
    h_hold = np.array([int(str(t)[-2:]) for t in ts_tr[va_h]])
    sc_dev = (h_dev % 3 == 0)
    W_rest = np.zeros((4, len(families)), dtype=np.float64)
    sc_rest_dev = sc_dev & (h_dev > 0)
    for v in range(4):
        preds_v = [oof_dev[f][sc_rest_dev, :, :, v] for f in families]
        W_rest[v] = fit_convex_weights_var(preds_v, Y_tr[va_d][sc_rest_dev, :, :, v], l2_reg=l2_reg)

    # Also fit joint weights on dev+hold for final full-data submission (when dev->hold proves stable)
    sc_hold = (h_hold % 3 == 0)
    sc_rest_hold = sc_hold & (h_hold > 0)
    W_rest_joint = np.zeros((4, len(families)), dtype=np.float64)
    for v in range(4):
        preds_v = [
            np.concatenate([oof_dev[f][sc_rest_dev, :, :, v], oof_hold[f][sc_rest_hold, :, :, v]], axis=0)
            for f in families
        ]
        y_v = np.concatenate([Y_tr[va_d][sc_rest_dev, :, :, v], Y_tr[va_h][sc_rest_hold, :, :, v]], axis=0)
        W_rest_joint[v] = fit_convex_weights_var(preds_v, y_v, l2_reg=l2_reg)

    # Optionally handle 00 UTC specialist + global families
    fams_00 = list(families)
    oof00_dev = {f: oof_dev[f][h_dev == 0] for f in families}
    oof00_hold = {f: oof_hold[f][h_hold == 0] for f in families}
    if fam_00:
        for f0 in fam_00:
            s_d = load_family_oofs([f'{f0}_00'], 'dev')[f'{f0}_00']
            s_h = load_family_oofs([f'{f0}_00'], 'hold')[f'{f0}_00']
            oof00_dev[f0] = s_d
            oof00_hold[f0] = s_h
            fams_00.append(f0)
            r0_d = evaluate_predictions(np.clip(s_d, lo_d, hi_d), Y_tr[va_d][h_dev == 0], ts_tr[va_d][h_dev == 0], label=f'{f0}_00UTC (dev)')
            r0_h = evaluate_predictions(np.clip(s_h, lo_h, hi_h), Y_tr[va_h][h_hold == 0], ts_tr[va_h][h_hold == 0], label=f'{f0}_00UTC (hold)')
            print(format_eval(r0_d))
            print(format_eval(r0_h))

    W_00_dev = np.zeros((4, len(fams_00)), dtype=np.float64)
    W_00_joint = np.zeros((4, len(fams_00)), dtype=np.float64)
    for v in range(4):
        W_00_dev[v] = fit_convex_weights_var(
            [oof00_dev[f][:, :, :, v] for f in fams_00],
            Y_tr[va_d][h_dev == 0, :, :, v],
            l2_reg=max(l2_reg, 0.05),
        )
        W_00_joint[v] = fit_convex_weights_var(
            [np.concatenate([oof00_dev[f][:, :, :, v], oof00_hold[f][:, :, :, v]], axis=0) for f in fams_00],
            np.concatenate([Y_tr[va_d][h_dev == 0, :, :, v], Y_tr[va_h][h_hold == 0, :, :, v]], axis=0),
            l2_reg=max(l2_reg, 0.05),
        )

    # Evaluate dev-fit weights out-of-sample on hold (first global-only, then +00UTC specialist)
    blend_hold_global = apply_var_weights(oof_hold, families, W_rest)
    r_glob_h = evaluate_predictions(np.clip(blend_hold_global, lo_h, hi_h), Y_tr[va_h], ts_tr[va_h], label='DevFit_Global (hold)')

    blend_hold_reg = blend_hold_global.copy()
    blend_hold_reg[h_hold == 0] = apply_var_weights(oof00_hold, fams_00, W_00_dev)
    r_reg_h = evaluate_predictions(np.clip(blend_hold_reg, lo_h, hi_h), Y_tr[va_h], ts_tr[va_h], label='DevFit_Regime00 (hold)')

    blend_dev_reg = apply_var_weights(oof_dev, families, W_rest)
    blend_dev_reg[h_dev == 0] = apply_var_weights(oof00_dev, fams_00, W_00_dev)
    r_reg_d = evaluate_predictions(np.clip(blend_dev_reg, lo_d, hi_d), Y_tr[va_d], ts_tr[va_d], label='DevFit_Regime00 (dev)')

    print('\n=== Optimized Blends ===')
    print(format_eval(r_glob_h))
    print(format_eval(r_reg_d))
    print(format_eval(r_reg_h))

    print('\nLearned W_rest_joint (rows=RH,T,U,V):', families)
    for v, vn in enumerate(VARS):
        print(f'  {vn}: {np.round(W_rest_joint[v], 3).tolist()}')
    print('Learned W_00_joint:', fams_00)
    for v, vn in enumerate(VARS):
        print(f'  {vn}: {np.round(W_00_joint[v], 3).tolist()}')

    cfg_out = {
        'families': families,
        'families_00': fams_00,
        'W_rest_dev': W_rest.tolist(),
        'W_rest_joint': W_rest_joint.tolist(),
        'W_00_dev': W_00_dev.tolist(),
        'W_00_joint': W_00_joint.tolist(),
        'hold_uniform_score': r_eq_h['score'],
        'hold_global_devfit_score': r_glob_h['score'],
        'hold_regime00_devfit_score': r_reg_h['score'],
    }
    if save_json:
        out_path = out_json or os.path.join(AQUI, 'blend_config.json')
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(cfg_out, f, indent=2)
        print(f'\nSaved {out_path}')
    return cfg_out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--families', required=True, help='Comma-separated family prefixes matching oof/{fam}_{split}_s*.npy')
    ap.add_argument('--fam00', default='', help='Optional comma-separated 00-UTC specialist prefixes')
    ap.add_argument('--l2', type=float, default=0.02)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    fams = [x.strip() for x in args.families.split(',') if x.strip()]
    fams0 = [x.strip() for x in args.fam00.split(',') if x.strip()]
    optimize_and_validate(fams, fam_00=fams0, l2_reg=args.l2, out_json=args.out)
