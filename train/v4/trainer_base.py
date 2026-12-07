"""Shared frame-model training, evaluation, AMP, EMA, and checkpointing harness for v4."""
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


def make_group_norm(c):
    for g in (8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


def build_clock_features(hours_utc, lead_00):
    """32-d UTC clock + same-day 00 UTC lead encoding."""
    ang = 2.0 * math.pi * hours_utc.float() / 24.0
    harm = torch.stack([fn(k * ang) for k in (1, 2, 3) for fn in (torch.sin, torch.cos)], dim=1)
    oh = F.one_hot(hours_utc.long(), 24).float()
    is00 = (hours_utc == 0).float().unsqueeze(1)
    lead = (lead_00.float() / 24.0).unsqueeze(1)
    return torch.cat([harm, oh, is00, lead], dim=1)


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x):
        if self.p <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.floor(keep + torch.rand(shape, dtype=x.dtype, device=x.device))
        return x / keep * mask


class SpatialSelfAttention(nn.Module):
    """Multi-head self-attention over small 2D spatial grids with learned 2D positional embedding."""
    def __init__(self, dim, height, width, heads=4):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, height * width, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2) + self.pos
        tn = self.norm1(t)
        attn_out, _ = self.attn(tn, tn, tn, need_weights=False)
        t = t + attn_out
        t = t + self.mlp(self.norm2(t))
        return t.transpose(1, 2).reshape(B, C, H, W)


def prepare_frame_split_data(
    split='dev',
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    causal_mode=False,
    base_mode='xi_hbias',
    compact_feats=True,
    feat_version='v4',
    recency_half_life=None,
    iw_mode=None,
    only_03_21=False,
    data_dir='data',
):
    """Assemble strictly leak-free train/eval tensors and base predictions."""
    from datetime import datetime
    X_tr, Y_tr, ts_tr, X_te, _, st = load_raw_data(data_dir)
    if feat_version == 'v10':
        from train.v4.features_v8 import build_static_features_v8
        from train.v4.features_v10 import assemble_features_v10
        sfeat = build_static_features_v8(st)
        asm_fn = assemble_features_v10
    elif feat_version == 'v9b':
        from train.v4.features_v8 import build_static_features_v8
        from train.v4.features_v9b import assemble_features_v9b
        sfeat = build_static_features_v8(st)
        asm_fn = assemble_features_v9b
    elif feat_version == 'v9':
        from train.v4.features_v8 import build_static_features_v8
        from train.v4.features_v9 import assemble_features_v9
        sfeat = build_static_features_v8(st)
        asm_fn = assemble_features_v9
    elif feat_version in ('v8', 'v8_cross'):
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

    feats_tr = asm_fn(X_tr, ts_tr, sfeat, st, offsets=offsets, limite=lim, causal_mode=causal_mode, compact_feats=compact_feats)
    feats_ev = feats_tr if split == 'full' else asm_fn(X_tr, ts_tr, sfeat, st, offsets=offsets, limite=None, causal_mode=causal_mode, compact_feats=compact_feats)

    ridge_state = None
    hbias_map = None
    if base_mode == 'xi':
        base_tr = feats_tr['Xi']
        base_ev = feats_ev['Xi']
    elif base_mode == 'xi_hbias':
        h_tr = feats_tr['hours_utc'][tr_mask]
        diff_tr = Y_tr[tr_mask] - feats_tr['Xi'][tr_mask]
        hbias_map = np.stack([diff_tr[h_tr == h].mean(0) for h in range(24)], axis=0).astype(np.float32)
        base_tr = feats_tr['Xi'] + hbias_map[feats_tr['hours_utc']]
        base_ev = feats_ev['Xi'] + hbias_map[feats_ev['hours_utc']]
    elif base_mode == 'ridge':
        _, ridge_state = fit_predict_ridge_baseline(feats_tr, Y_tr, tr_mask, {}, lam=40.0, residual_over_xi=True)
        base_tr = np.zeros_like(Y_tr)
        base_tr[tr_mask] = predict_ridge_from_state(feats_tr, tr_mask, ridge_state)
        base_ev = np.zeros_like(Y_tr)
        if va_mask.any():
            base_ev[va_mask] = predict_ridge_from_state(feats_ev, va_mask, ridge_state)
    elif base_mode == 'clim':
        h_tr = feats_tr['hours_utc'][tr_mask]
        Y_sub = Y_tr[tr_mask]
        hbias_map = np.stack([Y_sub[h_tr == h].mean(0) for h in range(24)], axis=0).astype(np.float32)
        base_tr = hbias_map[feats_tr['hours_utc']]
        base_ev = hbias_map[feats_ev['hours_utc']]
    else:
        raise ValueError(f'Unknown base_mode: {base_mode}')

    c_mu, c_sd = compute_channel_stats(feats_tr['coarse'], tr_mask)
    f_mu, f_sd = compute_channel_stats(feats_tr['fine_dyn'], tr_mask)
    s_mu = feats_tr['syn_vec'][tr_mask].mean(axis=0, keepdims=True).astype(np.float32)
    s_sd = np.maximum(feats_tr['syn_vec'][tr_mask].std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    xc_tr = ((feats_tr['coarse'][tr_mask] - c_mu) / c_sd).astype(np.float32)
    xf_tr = ((feats_tr['fine_dyn'][tr_mask] - f_mu) / f_sd).astype(np.float32)
    sv_tr = ((feats_tr['syn_vec'][tr_mask] - s_mu) / s_sd).astype(np.float32)

    sw_tr = np.ones(int(tr_mask.sum()), dtype=np.float32)
    if iw_mode == 'synoptic':
        from train.v4.importance_weights import compute_synoptic_importance_weights
        sw_tr = compute_synoptic_importance_weights(X_tr, X_te, tr_mask=tr_mask, power=0.5)
    elif recency_half_life is not None and float(recency_half_life) > 0.0:
        dts_tr = [datetime.strptime(str(t), '%Y%m%d%H') for t in ts_tr[tr_mask]]
        t_max = max(dts_tr)
        days_ago = np.array([(t_max - dt).total_seconds() / 86400.0 for dt in dts_tr], dtype=np.float32)
        sw_tr = np.power(0.5, days_ago / float(recency_half_life)).astype(np.float32)
        sw_tr = sw_tr / np.maximum(sw_tr.mean(), 1e-6)
    if only_03_21:
        h_sub = feats_tr['hours_utc'][tr_mask]
        sw_tr = sw_tr * (h_sub > 0).astype(np.float32)
        sw_tr = sw_tr / np.maximum(sw_tr.mean(), 1e-6)

    bundle = {
        'Y_tr': Y_tr,
        'ts_tr': ts_tr,
        'sfeat': sfeat,
        'tr_mask': tr_mask,
        'va_mask': va_mask,
        'xc_tr': xc_tr,
        'xf_tr': xf_tr,
        'sv_tr': sv_tr,
        'sw_tr': sw_tr,
        'h_tr': feats_tr['hours_utc'][tr_mask],
        'l_tr': feats_tr['anchor00_lead'][tr_mask],
        'b_tr': base_tr[tr_mask],
        'y_tr': Y_tr[tr_mask],
        'lo_clip': Y_tr[tr_mask].min(axis=(0, 1, 2)),
        'hi_clip': Y_tr[tr_mask].max(axis=(0, 1, 2)),
        'norm': dict(c_mu=c_mu, c_sd=c_sd, f_mu=f_mu, f_sd=f_sd, s_mu=s_mu, s_sd=s_sd),
        'ridge_state': ridge_state,
        'hbias_map': hbias_map,
        'compact_feats': bool(compact_feats),
        'feat_version': feat_version,
        'recency_half_life': recency_half_life,
    }
    if va_mask.any():
        bundle.update({
            'xc_va': ((feats_ev['coarse'][va_mask] - c_mu) / c_sd).astype(np.float32),
            'xf_va': ((feats_ev['fine_dyn'][va_mask] - f_mu) / f_sd).astype(np.float32),
            'sv_va': ((feats_ev['syn_vec'][va_mask] - s_mu) / s_sd).astype(np.float32),
            'h_va': feats_ev['hours_utc'][va_mask],
            'l_va': feats_ev['anchor00_lead'][va_mask],
            'b_va': base_ev[va_mask],
            'y_va': Y_tr[va_mask],
            'ts_va': ts_tr[va_mask],
        })
    return bundle


def train_frame_model(
    model_builder,
    arch_name,
    model_cfg,
    bundle,
    split='dev',
    seed=0,
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    causal_mode=False,
    base_mode='xi',
    loss_kind='metric',
    mse_mix=0.1,
    scored_boost=1.0,
    epochs=35,
    batch_size=32,
    lr=1.5e-3,
    wd=2e-2,
    noise_std=0.04,
    ema_decay=0.99,
    name='model',
    save_oof=False,
    save_ckpt=False,
    use_amp=False,
    custom_crit=None,
    notes='',
):
    """Unified PyTorch training & strict OOF evaluation loop optimized for GTX 1650."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    t0 = time.time()

    sfeat = bundle['sfeat']
    xc_tr = bundle['xc_tr']
    xf_tr = bundle['xf_tr']
    sv_tr = bundle['sv_tr']

    full_cfg = dict(
        c_coarse=int(xc_tr.shape[1]),
        c_fine=int(xf_tr.shape[1]),
        c_static=int(sfeat['norm'].shape[0]),
        syn_dim=int(sv_tr.shape[1]),
        offsets=list(offsets),
        causal_mode=bool(causal_mode),
        base_mode=base_mode,
        compact_feats=bool(bundle.get('compact_feats', False)),
        feat_version=bundle.get('feat_version', 'v4'),
        recency_half_life=bundle.get('recency_half_life', None),
        **model_cfg,
    )
    model = model_builder(full_cfg, sfeat['grid'], sfeat['norm']).to(device)

    ema_model = copy.deepcopy(model) if ema_decay > 0.0 else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_tr = len(xc_tr)
    tr_ids = np.arange(n_tr)
    steps_per_ep = math.ceil(n_tr / batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = min(2 * steps_per_ep, total_steps // 5)

    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    amp_on = bool(use_amp and device == 'cuda')
    scaler = torch.amp.GradScaler('cuda', init_scale=2**12, enabled=amp_on)
    mix_val = 1.0 if loss_kind == 'mse_s' else mse_mix
    crit = custom_crit.to(device) if custom_crit is not None else KaggleMetricLoss(mse_mix=mix_val, scored_boost=scored_boost).to(device)

    xc_t = torch.from_numpy(xc_tr)
    xf_t = torch.from_numpy(xf_tr)
    sv_t = torch.from_numpy(sv_tr)
    h_t = torch.from_numpy(bundle['h_tr']).long()
    l_t = torch.from_numpy(bundle['l_tr']).float()
    b_t = torch.from_numpy(bundle['b_tr']).float()
    y_t = torch.from_numpy(bundle['y_tr']).float()
    sw_np = bundle.get('sw_tr', None)
    sw_t = torch.from_numpy(sw_np).float() if sw_np is not None else torch.ones(n_tr, dtype=torch.float32)

    # Keep small tensors on GPU; pin large `xf_t` (~920 MB) in CPU RAM so 4 GB GPU never spills to WDDM
    if device == 'cuda':
        xc_t = xc_t.to(device)
        sv_t = sv_t.to(device)
        h_t = h_t.to(device)
        l_t = l_t.to(device)
        b_t = b_t.to(device)
        y_t = y_t.to(device)
        sw_t = sw_t.to(device)
        xf_t = xf_t.pin_memory()

    ema_params = list(ema_model.parameters()) if ema_model is not None else None
    mod_params = list(model.parameters())

    for ep in range(epochs):
        model.train()
        perm_np = rng.permutation(n_tr)
        perm_gpu = torch.from_numpy(perm_np).to(device) if device == 'cuda' else torch.from_numpy(perm_np)
        perm_cpu = torch.from_numpy(perm_np)
        ep_loss_t = torch.zeros((), device=device)
        n_b = 0
        for i in range(0, n_tr, batch_size):
            idx_g = perm_gpu[i:i + batch_size]
            idx_c = perm_cpu[i:i + batch_size]
            xc = xc_t[idx_g]
            xf = xf_t[idx_c].to(device, non_blocking=True)
            sv = sv_t[idx_g]
            hh = h_t[idx_g]
            ll = l_t[idx_g]
            bb = b_t[idx_g]
            yy = y_t[idx_g]
            sw = sw_t[idx_g]

            if noise_std > 0.0:
                xc = xc + noise_std * torch.randn_like(xc)
                xf = xf + noise_std * torch.randn_like(xf)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=amp_on):
                resid = model(xc, xf, sv, hh, ll)
                pred_phys = bb + resid.float()
                loss = crit(pred_phys, yy, hours_utc=hh, sample_weight=sw)

            if amp_on:
                old_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mod_params, 2.0)
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    sched.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod_params, 2.0)
                opt.step()
                sched.step()

            if ema_params is not None:
                with torch.no_grad():
                    torch._foreach_mul_(ema_params, ema_decay)
                    torch._foreach_add_(ema_params, [p.detach() for p in mod_params], alpha=1.0 - ema_decay)

            ep_loss_t.add_(loss.detach())
            n_b += 1

        if ep == 0 or (ep + 1) % 5 == 0 or ep == epochs - 1:
            el = time.time() - t0
            print(f'[{name} {split} s{seed}] ep {ep + 1}/{epochs} loss={float(ep_loss_t) / n_b:.4f} ({el:.1f}s, {el / (ep + 1):.2f}s/ep)', flush=True)

    eval_net = ema_model if ema_model is not None else model
    eval_net.eval()

    out_info = {'lo_clip': bundle['lo_clip'], 'hi_clip': bundle['hi_clip']}
    if bundle['va_mask'].any():
        xc_va = torch.from_numpy(bundle['xc_va'])
        xf_va = torch.from_numpy(bundle['xf_va'])
        sv_va = torch.from_numpy(bundle['sv_va'])
        h_va = torch.from_numpy(bundle['h_va']).long()
        l_va = torch.from_numpy(bundle['l_va']).float()

        preds_va = []
        with torch.inference_mode():
            for i in range(0, len(xc_va), 64):
                with torch.amp.autocast('cuda', enabled=amp_on):
                    r = eval_net(
                        xc_va[i:i + 64].to(device),
                        xf_va[i:i + 64].to(device),
                        sv_va[i:i + 64].to(device),
                        h_va[i:i + 64].to(device),
                        l_va[i:i + 64].to(device),
                    )
                preds_va.append(r.float().cpu().numpy())
        pred_raw = bundle['b_va'] + np.concatenate(preds_va, axis=0)
        pred_clip = np.clip(pred_raw, bundle['lo_clip'], bundle['hi_clip']).astype(np.float32)

        res = evaluate_predictions(pred_clip, bundle['y_va'], bundle['ts_va'], label=f'{name}_{split}_s{seed}')
        dt = time.time() - t0
        print(format_eval(res), flush=True)
        log_experiment(os.path.join(AQUI, 'experiment_log.csv'), eval_to_log_row(res, split, dt, notes))
        out_info['res'] = res
        out_info['pred_raw'] = pred_raw.astype(np.float32)
        out_info['pred_clip'] = pred_clip

        if save_oof:
            oof_dir = os.path.join(AQUI, 'oof')
            os.makedirs(oof_dir, exist_ok=True)
            np.save(os.path.join(oof_dir, f'{name}_{split}_s{seed}.npy'), pred_raw.astype(np.float32))

    if save_ckpt:
        ckpt_dir = os.path.join(RAIZ, 'models', 'v4')
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f'{name}_{split}_s{seed}.pt')
        torch.save({
            'arch': arch_name,
            'state_dict': {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in eval_net.state_dict().items()},
            'cfg': full_cfg,
            'norm': bundle['norm'],
            'ridge_state': bundle['ridge_state'],
            'hbias_map': bundle.get('hbias_map', None),
            'lo_clip': bundle['lo_clip'],
            'hi_clip': bundle['hi_clip'],
            'seed': seed,
        }, ckpt_path)
        print(f'Saved checkpoint {ckpt_path}', flush=True)

    del model, ema_model, opt, sched, crit, xc_t, xf_t, sv_t, h_t, l_t, b_t, y_t
    if device == 'cuda':
        torch.cuda.empty_cache()

    return out_info
