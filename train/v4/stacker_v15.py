"""Phase v15 Unified Convex Stacker:
Combines our existing v6 + v10 OOF families with ALL newly validated v15 paradigms
(thermo_spec_v9, fd3d_wind_v9, fd3d_all_v9, fd3d_thermo_v9, wind_spec_v9, windflow_v9,
thermodew_v9, dc_wind_spec_v9) — strictly handling variable-specialized families
(Wind specialists only eligible for U, V; Thermo specialists only eligible for RH, T!).

Runs strict bidirectional validation (fit on dev -> eval on hold, fit on hold -> eval on dev)
and saves joint optimal weights in blend_config_v15.json.
"""
import glob
import json
import os
import sys
import numpy as np
from scipy.optimize import minimize

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, 'train'))

from train.v4.common import S_SCALE, VARS, get_split_masks, load_raw_data
from train.generar_submission_v12_merged import SIGMAS_T, smooth_gauss_per_var

DATA_DIR = os.path.join(RAIZ, 'data')
OOF_DIR = os.path.join(AQUI, 'oof')

# Variable eligibility masks: (RH, T, U, V)
SPECIALIST_ELIGIBLE = {
    'thermo_spec_v9':    (True, True, False, False),
    'fd3d_thermo_v9':    (True, True, False, False),
    'dc_thermo_spec_v9': (True, True, False, False),
    'wind_spec_v9':      (False, False, True, True),
    'fd3d_wind_v9':      (False, False, True, True),
    'dc_wind_spec_v9':   (False, False, True, True),
}


def kscore(P, Y, ts):
    m = np.array([int(str(t)[-2:]) % 3 == 0 for t in ts])
    r = np.sqrt(np.mean((P[m] - Y[m]) ** 2, axis=(0, 1, 2))) / S_SCALE
    return float(1.0 - r.mean()), r


def fit_convex_weights_per_var(oof_list, Y_true, mask, elig_mask, l2_reg=1e-4):
    """Fit non-negative sum-to-1 convex weights per variable v minimizing RMSE_v + L2 reg."""
    M = len(oof_list)
    W = np.zeros((4, M), dtype=np.float64)
    for v in range(4):
        idx = [m for m in range(M) if elig_mask[m][v]]
        K = len(idx)
        P_sub = np.stack([oof_list[m][mask, ..., v] for m in idx], axis=0)  # (K, N, 70, 35)
        y_sub = Y_true[mask, ..., v]
        # Precompute Gram matrix G_ij = mean((P_i - y)*(P_j - y)) for ultra-fast exact quadratic opt!
        E = (P_sub - y_sub[None]).reshape(K, -1)
        G = (E @ E.T) / E.shape[1]
        G_reg = G + l2_reg * (S_SCALE[v] ** 2) * np.eye(K)

        def obj(w):
            return float(w @ G_reg @ w)

        def grad(w):
            return 2.0 * (G_reg @ w)

        res = minimize(
            obj,
            np.ones(K) / K,
            jac=grad,
            method='SLSQP',
            bounds=[(0.0, 1.0)] * K,
            constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
            options={'ftol': 1e-12, 'maxiter': 500},
        )
        w_opt = np.clip(res.x, 0.0, 1.0)
        w_opt /= w_opt.sum()
        for loc, m in enumerate(idx):
            W[v, m] = w_opt[loc]
    return W


def apply_weights(oof_list, W):
    out = np.zeros_like(oof_list[0], dtype=np.float64)
    for v in range(4):
        for m, P in enumerate(oof_list):
            if W[v, m] > 0:
                out[..., v] += W[v, m] * P[..., v]
    return out


def main():
    _, Y_tr, ts_tr, _, _, _ = load_raw_data(DATA_DIR)
    with open(os.path.join(AQUI, 'blend_config_v6.json')) as f:
        cfg6 = json.load(f)
    with open(os.path.join(AQUI, 'blend_config_v8.json')) as f:
        cfg8 = json.load(f)

    # Candidate new v15 families (include every family that has BOTH dev & hold OOFs)
    cand_v15 = [
        'thermo_spec_v9',
        'fd3d_thermo_v9',
        'dc_thermo_spec_v9',
        'fd3d_wind_v9',
        'wind_spec_v9',
        'dc_wind_spec_v9',
        'thermodew_v9',
        'windflow_v9',
    ]
    base_fams = sorted(set(cfg6['families']) | set(cfg8['families']))
    # Exclude banned stconvgru & swinspec (both use syn_vec in FiLM!)
    base_fams = [f for f in base_fams if 'stconvgru' not in f and 'swinspec' not in f]

    active_v15 = []
    for f in cand_v15:
        if glob.glob(os.path.join(OOF_DIR, f'{f}_dev_s*.npy')) and glob.glob(os.path.join(OOF_DIR, f'{f}_hold_s*.npy')):
            active_v15.append(f)

    all_fams = base_fams + active_v15
    elig = [SPECIALIST_ELIGIBLE.get(f, (True, True, True, True)) for f in all_fams]
    print(f'Base families ({len(base_fams)}): {base_fams}')
    print(f'New v15 families ({len(active_v15)}): {active_v15}\n')

    data = {}
    for sp in ('dev', 'hold'):
        _, va, _ = get_split_masks(ts_tr, sp)
        Yt = Y_tr[va].astype(np.float64)
        ts = ts_tr[va]
        hrs = np.array([int(str(t)[-2:]) for t in ts])
        oofs = [
            np.mean([np.load(p).astype(np.float64) for p in sorted(glob.glob(os.path.join(OOF_DIR, f'{f}_{sp}_s*.npy')))], axis=0)
            for f in all_fams
        ]
        spec00 = np.mean([np.load(p).astype(np.float64) for p in sorted(glob.glob(os.path.join(OOF_DIR, f'spec00_v6_00_{sp}_s*.npy')))], axis=0)
        data[sp] = (oofs, Yt, ts, hrs, spec00)

    # Compare BASE-ONLY vs BASE+v15 under STRICT bidirectional CV (dev->hold and hold->dev)!
    for label, f_subset in [('BASE ONLY (v6+v10)', list(range(len(base_fams)))), ('BASE + v15 NEW', list(range(len(all_fams))))]:
        print(f'=== {label} ===')
        sub_elig = [elig[i] for i in f_subset]
        for src, dst in [('dev', 'hold'), ('hold', 'dev')]:
            o_s, Y_s, _, h_s, _ = data[src]
            o_d, Y_d, ts_d, h_d, sp00_d = data[dst]
            m_s = (h_s > 0) & (h_s % 3 == 0)
            W = fit_convex_weights_per_var([o_s[i] for i in f_subset], Y_s, m_s, sub_elig, l2_reg=2e-4)
            P_d = apply_weights([o_d[i] for i in f_subset], W)
            P_d[h_d == 0] = sp00_d
            s_raw, r_raw = kscore(P_d, Y_d, ts_d)
            P_sm = smooth_gauss_per_var(P_d, ts_d, sigmas=SIGMAS_T, scored_only=True)
            s_sm, r_sm = kscore(P_sm, Y_d, ts_d)
            print(f'  {src:4s}->{dst:4s}: raw={s_raw:.5f} | +smooth={s_sm:.5f} | RMSE/S={[round(float(x),4) for x in r_sm]}')

    # Joint fit on dev + hold (03-21 UTC) for production weights
    o_cat = [np.concatenate([data['dev'][0][i], data['hold'][0][i]], axis=0) for i in range(len(all_fams))]
    Y_cat = np.concatenate([data['dev'][1], data['hold'][1]], axis=0)
    h_cat = np.concatenate([data['dev'][3], data['hold'][3]], axis=0)
    m_cat = (h_cat > 0) & (h_cat % 3 == 0)
    W_joint = fit_convex_weights_per_var(o_cat, Y_cat, m_cat, elig, l2_reg=2e-4)

    print('\n=== Joint Optimal Weights (dev + hold) — Families with >1% weight ===')
    for m, f in enumerate(all_fams):
        if W_joint[:, m].max() >= 0.01:
            print(f'  {f:20s}: RH={W_joint[0,m]:.3f}  T={W_joint[1,m]:.3f}  U={W_joint[2,m]:.3f}  V={W_joint[3,m]:.3f}')

    # Compute total weight captured by NEW v15 families!
    n_base = len(base_fams)
    v15_share = W_joint[:, n_base:].sum(axis=1)
    print(f'\n>>> Total NEW v15 share: RH={v15_share[0]*100:.1f}%  T={v15_share[1]*100:.1f}%  U={v15_share[2]*100:.1f}%  V={v15_share[3]*100:.1f}%')

    out_cfg = {
        'families': all_fams,
        'v15_families': active_v15,
        'W_rest_joint': W_joint.tolist(),
    }
    out_path = os.path.join(AQUI, 'blend_config_v15.json')
    with open(out_path, 'w') as f:
        json.dump(out_cfg, f, indent=2)
    print(f'Saved {out_path}')


if __name__ == '__main__':
    main()
