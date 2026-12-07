"""Phase 1 & 3D: Unified OOF 8-Hour Convex Stacker + Lightweight Spatial Meta-Learner + Calibration.

Strictly validates dev -> hold out-of-sample before fitting joint (dev+hold) weights for test.
"""
import argparse
import glob
import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import (
    S_SCALE,
    VARS,
    build_static_features,
    evaluate_predictions,
    format_eval,
    get_split_masks,
    load_raw_data,
)

OOF_DIR = os.path.join(AQUI, 'oof')


def load_available_oofs(families, split):
    loaded = {}
    for fam in families:
        pats = sorted(glob.glob(os.path.join(OOF_DIR, f'{fam}_{split}_s*.npy')))
        if pats:
            loaded[fam] = np.mean([np.load(p).astype(np.float64) for p in pats], axis=0)
    return loaded


def fit_convex_weights(preds_list, y_true_v, l2_reg=0.04, prior_w=None):
    M = len(preds_list)
    if M == 1:
        return np.array([1.0], dtype=np.float64)
    y = y_true_v.ravel()
    E = np.stack([p.ravel() - y for p in preds_list], axis=0)
    C = (E @ E.T) / float(y.size)
    l2_scaled = float(l2_reg * max(float(np.mean(np.diag(C))), 1e-6))
    w0 = np.full(M, 1.0 / M) if prior_w is None else np.asarray(prior_w, dtype=np.float64)

    def obj(w):
        return float(w @ C @ w + l2_scaled * np.sum((w - w0) ** 2))

    def jac(w):
        return 2.0 * (C @ w) + 2.0 * l2_scaled * (w - w0)

    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0, 'jac': lambda w: np.ones(M)})
    bounds = [(0.0, 1.0)] * M
    res = minimize(obj, w0, jac=jac, method='SLSQP', bounds=bounds, constraints=cons, options={'ftol': 1e-12})
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def apply_regime_weights(oof_dict, fam_order, W_4xM):
    first = oof_dict[fam_order[0]]
    out = np.zeros_like(first, dtype=np.float64)
    for v in range(4):
        for m, f in enumerate(fam_order):
            out[..., v] += W_4xM[v, m] * oof_dict[f][..., v]
    return out


def apply_hourly_weights(oof_dict, fam_order, hours, W_8x4xM, oof00_dict=None, fam00_order=None, W00_4xM=None):
    first = oof_dict[fam_order[0]]
    out = np.zeros_like(first, dtype=np.float64)
    for hi, h in enumerate(range(0, 24, 3)):
        mask = (hours == h)
        if not mask.any():
            continue
        if h == 0 and oof00_dict is not None and fam00_order is not None and W00_4xM is not None:
            for v in range(4):
                for m, f in enumerate(fam00_order):
                    out[mask, ..., v] += W00_4xM[v, m] * oof00_dict[f][..., v]
        else:
            for v in range(4):
                for m, f in enumerate(fam_order):
                    out[mask, ..., v] += W_8x4xM[hi, v, m] * oof_dict[f][mask, ..., v]
    return out


class SpatialMetaNet(nn.Module):
    """Lightweight (~25k params) spatial residual stacker over ensemble mean, spread, and terrain."""
    def __init__(self, in_ch=11, hidden=24):
        super().__init__()
        self.register_buffer('scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 4, 1, 1))
        self.hour_emb = nn.Embedding(24, hidden)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
        )
        self.body = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
            nn.Dropout2d(0.15),
            nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2),
            nn.GroupNorm(4, hidden),
            nn.GELU(),
        )
        self.head = nn.Conv2d(hidden, 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, hours_utc):
        h = self.stem(x) + self.hour_emb(hours_utc).unsqueeze(-1).unsqueeze(-1)
        h = h + self.body(h)
        out = self.head(h) * self.scale
        return out.permute(0, 2, 3, 1).contiguous()


def build_stacker_inputs(pred_ens, oof_dict, fams, static_norm):
    """Build (N, 11, 70, 35) features: normalized ens, inter-family std, and top terrain channels."""
    stack = np.stack([oof_dict[f] for f in fams], axis=0)  # (M, N, 70, 35, 4)
    spread = stack.std(axis=0)  # (N, 70, 35, 4)
    # Normalize pred_ens and spread by S_SCALE
    sc = S_SCALE.reshape(1, 1, 1, 4)
    ens_n = ((pred_ens - pred_ens.mean(axis=0, keepdims=True)) / sc).transpose(0, 3, 1, 2)
    spr_n = (spread / sc).transpose(0, 3, 1, 2)
    # Terrain channels: dem(0), subgrid_dz(2), slope_mag(5)
    terr = np.broadcast_to(static_norm[[0, 2, 5]][None], (len(pred_ens), 3, 70, 35))
    return np.concatenate([ens_n, spr_n, terr], axis=1).astype(np.float32)


def run_stacker(families, fam_00=('spec00_v6',), l2_reg=0.04, train_spatial=True):
    _, Y_tr, ts_tr, _, _, st = load_raw_data(os.path.join(RAIZ, 'data'))
    sfeat = build_static_features(st)
    tr_d, va_d, _ = get_split_masks(ts_tr, 'dev')
    tr_h, va_h, _ = get_split_masks(ts_tr, 'hold')
    lo_d, hi_d = Y_tr[tr_d].min(axis=(0, 1, 2)), Y_tr[tr_d].max(axis=(0, 1, 2))
    lo_h, hi_h = Y_tr[tr_h].min(axis=(0, 1, 2)), Y_tr[tr_h].max(axis=(0, 1, 2))

    oof_d = load_available_oofs(families, 'dev')
    oof_h = load_available_oofs(families, 'hold')
    active_fams = [f for f in families if f in oof_d and f in oof_h]
    print(f'Active families ({len(active_fams)}): {active_fams}')

    for f in active_fams:
        rd = evaluate_predictions(np.clip(oof_d[f], lo_d, hi_d), Y_tr[va_d], ts_tr[va_d], label=f'{f} (dev)')
        rh = evaluate_predictions(np.clip(oof_h[f], lo_h, hi_h), Y_tr[va_h], ts_tr[va_h], label=f'{f} (hold)')
        print(format_eval(rd))
        print(format_eval(rh))

    h_d = np.array([int(str(t)[-2:]) for t in ts_tr[va_d]])
    h_h = np.array([int(str(t)[-2:]) for t in ts_tr[va_h]])

    # 1. Uniform baseline
    unif = np.full((4, len(active_fams)), 1.0 / len(active_fams))
    eq_d = apply_regime_weights(oof_d, active_fams, unif)
    eq_h = apply_regime_weights(oof_h, active_fams, unif)
    print('\n=== Ensemble Benchmarks ===')
    print(format_eval(evaluate_predictions(np.clip(eq_d, lo_d, hi_d), Y_tr[va_d], ts_tr[va_d], label='Uniform (dev)')))
    print(format_eval(evaluate_predictions(np.clip(eq_h, lo_h, hi_h), Y_tr[va_h], ts_tr[va_h], label='Uniform (hold)')))

    # 2. 2-regime convex weights (00 vs 03-21)
    fams_00 = list(active_fams)
    oof00_d = {f: oof_d[f][h_d == 0] for f in active_fams}
    oof00_h = {f: oof_h[f][h_h == 0] for f in active_fams}
    for f0 in fam_00:
        pats_d = sorted(glob.glob(os.path.join(OOF_DIR, f'{f0}_00_dev_s*.npy')))
        pats_h = sorted(glob.glob(os.path.join(OOF_DIR, f'{f0}_00_hold_s*.npy')))
        if pats_d and pats_h:
            oof00_d[f0] = np.mean([np.load(p).astype(np.float64) for p in pats_d], axis=0)
            oof00_h[f0] = np.mean([np.load(p).astype(np.float64) for p in pats_h], axis=0)
            fams_00.append(f0)

    sc_rest_d = (h_d % 3 == 0) & (h_d > 0)
    sc_rest_h = (h_h % 3 == 0) & (h_h > 0)
    W_rest_d = np.zeros((4, len(active_fams)))
    W_rest_j = np.zeros((4, len(active_fams)))
    for v in range(4):
        W_rest_d[v] = fit_convex_weights([oof_d[f][sc_rest_d, ..., v] for f in active_fams], Y_tr[va_d][sc_rest_d, ..., v], l2_reg=l2_reg)
        W_rest_j[v] = fit_convex_weights(
            [np.concatenate([oof_d[f][sc_rest_d, ..., v], oof_h[f][sc_rest_h, ..., v]], axis=0) for f in active_fams],
            np.concatenate([Y_tr[va_d][sc_rest_d, ..., v], Y_tr[va_h][sc_rest_h, ..., v]], axis=0),
            l2_reg=l2_reg,
        )

    W_00_d = np.zeros((4, len(fams_00)))
    W_00_j = np.zeros((4, len(fams_00)))
    for v in range(4):
        W_00_d[v] = fit_convex_weights([oof00_d[f][..., v] for f in fams_00], Y_tr[va_d][h_d == 0, ..., v], l2_reg=max(l2_reg, 0.08))
        W_00_j[v] = fit_convex_weights(
            [np.concatenate([oof00_d[f][..., v], oof00_h[f][..., v]], axis=0) for f in fams_00],
            np.concatenate([Y_tr[va_d][h_d == 0, ..., v], Y_tr[va_h][h_h == 0, ..., v]], axis=0),
            l2_reg=max(l2_reg, 0.08),
        )

    reg2_h = apply_regime_weights(oof_h, active_fams, W_rest_d)
    reg2_h[h_h == 0] = apply_regime_weights(oof00_h, fams_00, W_00_d)
    print(format_eval(evaluate_predictions(np.clip(reg2_h, lo_h, hi_h), Y_tr[va_h], ts_tr[va_h], label='DevFit_2Regime (hold)')))

    # 3. 8-Hour convex weights (shrink toward W_rest_d)
    W_8h_d = np.zeros((8, 4, len(active_fams)))
    W_8h_j = np.zeros((8, 4, len(active_fams)))
    for hi, h in enumerate(range(0, 24, 3)):
        if h == 0:
            continue
        md = (h_d == h)
        mh = (h_h == h)
        for v in range(4):
            W_8h_d[hi, v] = fit_convex_weights([oof_d[f][md, ..., v] for f in active_fams], Y_tr[va_d][md, ..., v], l2_reg=0.15, prior_w=W_rest_d[v])
            W_8h_j[hi, v] = fit_convex_weights(
                [np.concatenate([oof_d[f][md, ..., v], oof_h[f][mh, ..., v]], axis=0) for f in active_fams],
                np.concatenate([Y_tr[va_d][md, ..., v], Y_tr[va_h][mh, ..., v]], axis=0),
                l2_reg=0.15, prior_w=W_rest_j[v],
            )

    reg8_h = apply_hourly_weights(oof_h, active_fams, h_h, W_8h_d, oof00_h, fams_00, W_00_d)
    print(format_eval(evaluate_predictions(np.clip(reg8_h, lo_h, hi_h), Y_tr[va_h], ts_tr[va_h], label='DevFit_8Hour (hold)')))

    # 4. Lightweight Spatial Meta-Learner (fit on dev scored 03-21 UTC only; keep 00 UTC pure specialist)
    reg2_d = apply_regime_weights(oof_d, active_fams, W_rest_d)
    reg2_d[h_d == 0] = apply_regime_weights(oof00_d, fams_00, W_00_d)
    if train_spatial:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        sc_d = (h_d % 3 == 0) & (h_d > 0)
        X_meta_d = build_stacker_inputs(reg2_d[sc_d], {f: oof_d[f][sc_d] for f in active_fams}, active_fams, sfeat['norm'])
        X_meta_h = build_stacker_inputs(reg2_h, oof_h, active_fams, sfeat['norm'])

        torch.manual_seed(0)
        net = SpatialMetaNet(in_ch=X_meta_d.shape[1], hidden=24).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.15)
        xd = torch.from_numpy(X_meta_d).to(device)
        hd_t = torch.from_numpy(h_d[sc_d]).long().to(device)
        bd = torch.from_numpy(reg2_d[sc_d].astype(np.float32)).to(device)
        yd = torch.from_numpy(Y_tr[va_d][sc_d].astype(np.float32)).to(device)
        sc_t = torch.tensor(S_SCALE, dtype=torch.float32, device=device).view(1, 1, 1, 4)

        for ep in range(25):
            net.train()
            opt.zero_grad()
            pred = bd + net(xd, hd_t)
            loss = torch.sqrt(((pred - yd) / sc_t).pow(2).mean(dim=(0, 1, 2)) + 1e-6).mean()
            loss.backward()
            opt.step()

        net.eval()
        with torch.inference_mode():
            corr_h = net(torch.from_numpy(X_meta_h).to(device), torch.from_numpy(h_h).long().to(device)).cpu().numpy()
        meta_h = reg2_h.copy()
        meta_h[h_h > 0] = reg2_h[h_h > 0] + corr_h[h_h > 0]
        print(format_eval(evaluate_predictions(np.clip(meta_h, lo_h, hi_h), Y_tr[va_h], ts_tr[va_h], label='DevFit_SpatialMeta (hold)')))

        # Fit final SpatialMetaNet on joint (dev + hold) 03-21 UTC scored hours for deployment
        reg2_j_d = apply_regime_weights(oof_d, active_fams, W_rest_j)
        reg2_j_h = apply_regime_weights(oof_h, active_fams, W_rest_j)
        sc_h = (h_h % 3 == 0) & (h_h > 0)
        X_meta_j = np.concatenate([
            build_stacker_inputs(reg2_j_d[sc_d], {f: oof_d[f][sc_d] for f in active_fams}, active_fams, sfeat['norm']),
            build_stacker_inputs(reg2_j_h[sc_h], {f: oof_h[f][sc_h] for f in active_fams}, active_fams, sfeat['norm']),
        ], axis=0)
        h_j = np.concatenate([h_d[sc_d], h_h[sc_h]], axis=0)
        b_j = np.concatenate([reg2_j_d[sc_d], reg2_j_h[sc_h]], axis=0).astype(np.float32)
        y_j = np.concatenate([Y_tr[va_d][sc_d], Y_tr[va_h][sc_h]], axis=0).astype(np.float32)

        torch.manual_seed(0)
        net_j = SpatialMetaNet(in_ch=X_meta_j.shape[1], hidden=24).to(device)
        opt_j = torch.optim.AdamW(net_j.parameters(), lr=1e-3, weight_decay=0.15)
        xj_t = torch.from_numpy(X_meta_j).to(device)
        hj_t = torch.from_numpy(h_j).long().to(device)
        bj_t = torch.from_numpy(b_j).to(device)
        yj_t = torch.from_numpy(y_j).to(device)
        for ep in range(25):
            net_j.train()
            opt_j.zero_grad()
            pred = bj_t + net_j(xj_t, hj_t)
            loss = torch.sqrt(((pred - yj_t) / sc_t).pow(2).mean(dim=(0, 1, 2)) + 1e-6).mean()
            loss.backward()
            opt_j.step()
        os.makedirs(os.path.join(RAIZ, 'models', 'v4'), exist_ok=True)
        meta_path = os.path.join(RAIZ, 'models', 'v4', 'spatial_stacker_v6.pt')
        torch.save({'state_dict': net_j.state_dict(), 'families': active_fams, 'in_ch': int(X_meta_j.shape[1])}, meta_path)
        print(f'Saved {meta_path}')

    cfg = {
        'families': active_fams,
        'families_00': fams_00,
        'W_rest_joint': np.round(W_rest_j, 4).tolist(),
        'W_00_joint': np.round(W_00_j, 4).tolist(),
        'W_8h_joint': np.round(W_8h_j, 4).tolist(),
    }
    out_json = os.path.join(AQUI, 'blend_config_v6.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2)
    print(f'Saved {out_json}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--families', default='resunet_v6,windflow_v6,convnext_v6,uno_v6,thermodew_v6,swinspec,stconvgru')
    ap.add_argument('--fam00', default='spec00_v6')
    ap.add_argument('--no_spatial', action='store_true')
    args = ap.parse_args()
    fams = [x.strip() for x in args.families.split(',') if x.strip()]
    f00 = [x.strip() for x in args.fam00.split(',') if x.strip()]
    run_stacker(fams, fam_00=f00, train_spatial=not args.no_spatial)
