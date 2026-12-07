"""Dedicated 00 UTC Specialist: lightweight multi-scale SE-ResUNet trained strictly
on 00 UTC samples (WRF initialization state) over physical Xi(00) + static bias (or Ridge).
"""
import argparse
import copy
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import (
    KaggleMetricLoss,
    S_SCALE,
    assemble_features_for_split,
    build_static_features,
    compute_channel_stats,
    eval_to_log_row,
    evaluate_predictions,
    fit_predict_ridge_baseline,
    format_eval,
    get_split_masks,
    load_raw_data,
    log_experiment,
    predict_ridge_from_state,
)


def _gn(c):
    for g in (8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


class ResBlock2D(nn.Module):
    def __init__(self, cin, cout, drop=0.1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = _gn(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n2 = _gn(cout)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.drop(h)
        h = self.n2(self.c2(h))
        return F.silu(self.skip(x) + h)


class ZeroUTCSpecialistNet(nn.Module):
    def __init__(self, c_coarse, c_fine, c_static, grid, static_norm, width=28, coarse_w=32, drop=0.12):
        super().__init__()
        self.register_buffer('grid', torch.from_numpy(grid))
        self.register_buffer('static_norm', torch.from_numpy(static_norm).unsqueeze(0))
        self.register_buffer('s_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 4))

        self.c_enc = nn.Sequential(
            ResBlock2D(c_coarse, coarse_w, drop=drop * 0.5),
            ResBlock2D(coarse_w, coarse_w, drop=drop * 0.5),
        )
        self.spatial_map = nn.Parameter(torch.zeros(1, 8, 70, 35))
        nn.init.trunc_normal_(self.spatial_map, std=0.01)

        in_f = coarse_w + c_fine + c_static + 8
        w1, w2, w3 = width, int(width * 1.5), width * 2
        self.e1 = ResBlock2D(in_f, w1, drop=0.0)
        self.e2 = ResBlock2D(w1, w2, drop=drop * 0.5)
        self.bot = ResBlock2D(w2, w3, drop=drop)
        self.u2 = ResBlock2D(w3 + w2, w2, drop=drop * 0.5)
        self.u1 = ResBlock2D(w2 + w1, w1, drop=0.0)
        self.out = nn.Conv2d(w1, 4, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_coarse, x_fine):
        B = x_coarse.shape[0]
        fc = F.grid_sample(self.c_enc(x_coarse), self.grid.expand(B, -1, -1, -1), mode='bilinear', align_corners=True)
        x = torch.cat([fc, x_fine, self.static_norm.expand(B, -1, -1, -1), self.spatial_map.expand(B, -1, -1, -1)], dim=1)
        x = F.pad(x, (2, 3, 1, 1), mode='replicate')  # 72x40 -> /4 = 18x10 exact
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        b = self.bot(F.avg_pool2d(e2, 2))
        d2 = self.u2(torch.cat([F.interpolate(b, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1))
        d1 = self.u1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1))
        out = self.out(d1)[:, :, 1:-1, 2:-3]
        return out.permute(0, 2, 3, 1) * self.s_scale


def run_00utc_specialist(
    split='dev',
    seed=0,
    offsets=(-3, -2, -1, 0, 1, 2, 3),
    causal_mode=False,
    base_mode='bias00',
    width=28,
    epochs=80,
    batch_size=16,
    lr=1.0e-3,
    wd=5e-2,
    noise_std=0.06,
    drop=0.12,
    ema_decay=0.985,
    name='spec00',
    feat_version='v4',
    save_oof=False,
    save_ckpt=False,
    data_dir='data',
):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)

    t0 = time.time()
    X_tr, Y_tr, ts_tr, _, _, st = load_raw_data(data_dir)
    if feat_version in ('v8', 'v8_cross'):
        from train.v4.features_v8 import assemble_features_v8, build_static_features_v8
        sfeat = build_static_features_v8(st)
        _intra = (feat_version == 'v8')
        asm_fn = lambda *a, **kw: assemble_features_v8(*a, intra_day=_intra, **kw)
    elif feat_version == 'v6':
        from train.v4.features_v6 import assemble_features_v6, build_static_features_v6
        sfeat = build_static_features_v6(st)
        asm_fn = assemble_features_v6
    else:
        sfeat = build_static_features(st)
        asm_fn = assemble_features_for_split
    tr_mask, va_mask, lim = get_split_masks(ts_tr, split)

    feats_tr = asm_fn(X_tr, ts_tr, sfeat, st, offsets=offsets, limite=lim, causal_mode=causal_mode)
    feats_ev = feats_tr if split == 'full' else asm_fn(X_tr, ts_tr, sfeat, st, offsets=offsets, limite=None, causal_mode=causal_mode)

    tr_00 = tr_mask & (feats_tr['hours_utc'] == 0)
    va_00 = va_mask & (feats_ev['hours_utc'] == 0)

    bias00 = None
    ridge_state = None
    if base_mode == 'bias00':
        bias00 = (Y_tr[tr_00] - feats_tr['Xi'][tr_00]).mean(axis=0, keepdims=True).astype(np.float32)  # (1, 70, 35, 4)
        base_tr = feats_tr['Xi'][tr_00] + bias00
        base_ev = feats_ev['Xi'][va_00] + bias00 if va_00.any() else None
    elif base_mode == 'ridge':
        _, ridge_state = fit_predict_ridge_baseline(feats_tr, Y_tr, tr_mask, {}, lam=60.0, residual_over_xi=True)
        base_tr = predict_ridge_from_state(feats_tr, tr_00, ridge_state)
        base_ev = predict_ridge_from_state(feats_ev, va_00, ridge_state) if va_00.any() else None
    else:
        raise ValueError(base_mode)

    c_mu, c_sd = compute_channel_stats(feats_tr['coarse'], tr_00)
    f_mu, f_sd = compute_channel_stats(feats_tr['fine_dyn'], tr_00)

    xc_tr = ((feats_tr['coarse'][tr_00] - c_mu) / c_sd).astype(np.float32)
    xf_tr = ((feats_tr['fine_dyn'][tr_00] - f_mu) / f_sd).astype(np.float32)
    b_tr_t = torch.from_numpy(base_tr).float().to(device)
    y_tr_t = torch.from_numpy(Y_tr[tr_00]).float().to(device)
    xc_t = torch.from_numpy(xc_tr).to(device)
    xf_t = torch.from_numpy(xf_tr).to(device)

    model = ZeroUTCSpecialistNet(
        c_coarse=xc_tr.shape[1],
        c_fine=xf_tr.shape[1],
        c_static=sfeat['norm'].shape[0],
        grid=sfeat['grid'],
        static_norm=sfeat['norm'],
        width=width,
        drop=drop,
    ).to(device)

    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps_per_ep = math.ceil(len(xc_tr) / batch_size)
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    crit = KaggleMetricLoss(mse_mix=0.1, scored_boost=1.0).to(device)
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))

    ids = np.arange(len(xc_tr))
    for ep in range(epochs):
        model.train()
        rng.shuffle(ids)
        for i in range(0, len(ids), batch_size):
            idx = ids[i:i + batch_size]
            xc = xc_t[idx]
            xf = xf_t[idx]
            if noise_std > 0:
                xc = xc + noise_std * torch.randn_like(xc)
                xf = xf + noise_std * torch.randn_like(xf)
            opt.zero_grad(set_to_none=True)
            pred = b_tr_t[idx] + model(xc, xf)
            loss = crit(pred, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm.detach(), alpha=1.0 - ema_decay)

    ema_model.eval()
    lo_clip = Y_tr[tr_mask].min(axis=(0, 1, 2))
    hi_clip = Y_tr[tr_mask].max(axis=(0, 1, 2))

    out_info = {'lo_clip': lo_clip, 'hi_clip': hi_clip}
    if va_00.any():
        xc_va = torch.from_numpy(((feats_ev['coarse'][va_00] - c_mu) / c_sd).astype(np.float32)).to(device)
        xf_va = torch.from_numpy(((feats_ev['fine_dyn'][va_00] - f_mu) / f_sd).astype(np.float32)).to(device)
        with torch.inference_mode():
            resid_va = ema_model(xc_va, xf_va).cpu().numpy()
        pred_raw = base_ev + resid_va
        pred_clip = np.clip(pred_raw, lo_clip, hi_clip).astype(np.float32)

        res = evaluate_predictions(pred_clip, Y_tr[va_00], ts_tr[va_00], label=f'{name}_{split}_s{seed}')
        dt = time.time() - t0
        print(format_eval(res))
        log_experiment(os.path.join(AQUI, 'experiment_log.csv'), eval_to_log_row(res, split, dt, f'00UTC only base={base_mode},w={width},ep={epochs}'))
        out_info['res'] = res
        out_info['pred_raw'] = pred_raw.astype(np.float32)

        if save_oof:
            oof_dir = os.path.join(AQUI, 'oof')
            os.makedirs(oof_dir, exist_ok=True)
            np.save(os.path.join(oof_dir, f'{name}_00_{split}_s{seed}.npy'), pred_raw.astype(np.float32))

    if save_ckpt:
        ckpt_dir = os.path.join(RAIZ, 'models', 'v4')
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f'{name}_{split}_s{seed}.pt')
        torch.save({
            'arch': 'ZeroUTCSpecialistNet',
            'state_dict': {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in ema_model.state_dict().items()},
            'cfg': dict(
                c_coarse=int(xc_tr.shape[1]),
                c_fine=int(xf_tr.shape[1]),
                c_static=int(sfeat['norm'].shape[0]),
                width=int(width),
                drop=float(drop),
                offsets=list(offsets),
                causal_mode=bool(causal_mode),
                base_mode=base_mode,
                feat_version=feat_version,
                compact_feats=True,
            ),
            'norm': dict(c_mu=c_mu, c_sd=c_sd, f_mu=f_mu, f_sd=f_sd),
            'bias00': bias00,
            'ridge_state': ridge_state,
            'lo_clip': lo_clip,
            'hi_clip': hi_clip,
            'seed': seed,
        }, ckpt_path)
        print(f'Saved checkpoint {ckpt_path}', flush=True)

    return out_info


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nombre', default='spec00')
    ap.add_argument('--bloque', default='dev')
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--base_mode', default='bias00', choices=['bias00', 'ridge'])
    ap.add_argument('--feat_version', default='v4', choices=['v4', 'v6', 'v8', 'v8_cross'])
    ap.add_argument('--causal', action='store_true')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--save_oof', action='store_true')
    ap.add_argument('--save_ckpt', action='store_true')
    args = ap.parse_args()
    run_00utc_specialist(
        split=args.bloque,
        seed=args.semilla,
        base_mode=args.base_mode,
        causal_mode=args.causal,
        epochs=args.epochs,
        name=args.nombre,
        feat_version=args.feat_version,
        save_oof=args.save_oof,
        save_ckpt=args.save_ckpt,
        data_dir=os.path.join(RAIZ, 'data'),
    )
