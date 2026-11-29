"""Family 3: FullDaySTUNet — Factorized Spatiotemporal 24-Hour Day-Sequence U-Net +
Temporal Transformer Attention. Processes entire UTC days (B, 24, ...) jointly so every
hour directly attends to 00 UTC initialization and the full diurnal synoptic evolution.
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
from train.v4.trainer_base import (
    DropPath,
    SpatialSelfAttention,
    build_clock_features,
    make_group_norm,
)


class FiLMRes2D(nn.Module):
    def __init__(self, cin, cout, cond_dim, drop_path=0.0):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = make_group_norm(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n2 = make_group_norm(cout)
        self.film = nn.Linear(cond_dim, 2 * cout)
        self.dp = DropPath(drop_path)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        h = F.silu(self.n1(self.c1(x)))
        g, b = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + g.unsqueeze(-1).unsqueeze(-1)) + b.unsqueeze(-1).unsqueeze(-1)
        h = self.n2(self.c2(h))
        return F.silu(self.skip(x) + self.dp(h))


class TemporalTransformerBlock(nn.Module):
    """Per-spatial-location 24-hour temporal self-attention + temporal Conv1d + FFN."""
    def __init__(self, dim, heads=4, causal=False):
        super().__init__()
        self.causal = causal
        self.pos = nn.Parameter(torch.zeros(1, 24, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.tconv = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x_bt, valid_mask):
        # x_bt: (B, T=24, C, H, W), valid_mask: (B, T=24) bool
        B, T, C, H, W = x_bt.shape
        # Flatten spatial positions into batch: (B*H*W, T, C)
        seq = x_bt.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C) + self.pos[:, :T, :]
        kpm = (~valid_mask).unsqueeze(1).expand(B, H * W, T).reshape(B * H * W, T)
        # Guard against rows that are completely masked (not expected, but safe)
        all_masked = kpm.all(dim=1, keepdim=True)
        kpm = kpm & (~all_masked)

        attn_mask = None
        if self.causal:
            attn_mask = torch.triu(torch.ones(T, T, device=x_bt.device, dtype=torch.bool), diagonal=1)

        sn = self.norm1(seq)
        aout, _ = self.attn(sn, sn, sn, key_padding_mask=kpm, attn_mask=attn_mask, need_weights=False)
        if not self.causal:
            conv_term = self.tconv(sn.transpose(1, 2)).transpose(1, 2)
            seq = seq + aout + 0.5 * conv_term
        else:
            seq = seq + aout
        seq = seq + self.mlp(self.norm2(seq))
        return seq.reshape(B, H, W, T, C).permute(0, 3, 4, 1, 2)


class FullDaySTUNet(nn.Module):
    def __init__(
        self,
        c_coarse,
        c_fine,
        c_static,
        syn_dim,
        grid,
        static_norm,
        width=32,
        coarse_w=48,
        static_map_ch=8,
        drop_path=0.08,
        drop2d=0.10,
        use_sattn=False,
        use_syn_cond=False,
        causal_mode=False,
        dual_head=True,
    ):
        super().__init__()
        self.register_buffer('grid', torch.from_numpy(grid))
        self.register_buffer('static_norm', torch.from_numpy(static_norm).unsqueeze(0))
        self.register_buffer('s_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 1, 4))
        self.dual_head = dual_head
        self.use_syn_cond = use_syn_cond

        cond_dim = 64
        in_cond = 32 + (syn_dim if use_syn_cond else 0)
        self.cond_mlp = nn.Sequential(
            nn.Linear(in_cond, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # Coarse 17x13 spatiotemporal encoder
        self.c_stem = nn.Sequential(nn.Conv2d(c_coarse, coarse_w, 3, padding=1), make_group_norm(coarse_w), nn.SiLU())
        self.c_blk = FiLMRes2D(coarse_w, coarse_w, cond_dim)
        self.c_sattn = SpatialSelfAttention(coarse_w, 17, 13, heads=4) if use_sattn else nn.Identity()
        self.c_tattn = TemporalTransformerBlock(coarse_w, heads=4, causal=causal_mode)

        self.spatial_map = nn.Parameter(torch.zeros(1, static_map_ch, 70, 35))

        in_fine = coarse_w + c_fine + c_static + static_map_ch
        w1 = width
        w2 = ((int(width * 1.5) + 7) // 8) * 8
        w3 = width * 2
        w4 = ((int(width * 2.5) + 7) // 8) * 8

        self.drop2d = nn.Dropout2d(drop2d) if drop2d > 0.0 else nn.Identity()
        self.f_stem = nn.Sequential(nn.Conv2d(in_fine, w1, 1), make_group_norm(w1), nn.SiLU())
        self.e1 = FiLMRes2D(w1, w1, cond_dim, drop_path=0.0)
        self.e2 = FiLMRes2D(w1, w2, cond_dim, drop_path=drop_path * 0.4)
        self.e3 = FiLMRes2D(w2, w3, cond_dim, drop_path=drop_path * 0.7)
        self.e3_t = TemporalTransformerBlock(w3, heads=4, causal=causal_mode)

        self.bot1 = FiLMRes2D(w3, w4, cond_dim, drop_path=drop_path)
        self.bot_s = SpatialSelfAttention(w4, 9, 5, heads=4) if use_sattn else nn.Identity()
        self.bot_t = TemporalTransformerBlock(w4, heads=4, causal=causal_mode)
        self.bot2 = FiLMRes2D(w4, w4, cond_dim, drop_path=drop_path)

        self.u3 = FiLMRes2D(w4 + w3, w3, cond_dim, drop_path=drop_path * 0.5)
        self.u2 = FiLMRes2D(w3 + w2, w2, cond_dim, drop_path=drop_path * 0.25)
        self.u1 = FiLMRes2D(w2 + w1, w1, cond_dim, drop_path=0.0)
        self.ref = nn.Identity()

        self.head_rest = nn.Conv2d(w1, 4, 1)
        nn.init.zeros_(self.head_rest.weight)
        nn.init.zeros_(self.head_rest.bias)
        if dual_head:
            self.head_00 = nn.Conv2d(w1, 4, 1)
            nn.init.zeros_(self.head_00.weight)
            nn.init.zeros_(self.head_00.bias)

    def forward(self, xc_seq, xf_seq, sv_seq, h_seq, l_seq, valid_mask):
        # Inputs: (B, T=24, ...)
        B, T = xc_seq.shape[:2]
        BT = B * T
        xc_f = xc_seq.reshape(BT, *xc_seq.shape[2:])
        xf_f = xf_seq.reshape(BT, *xf_seq.shape[2:])
        sv_f = sv_seq.reshape(BT, -1)
        h_f = h_seq.reshape(BT)
        l_f = l_seq.reshape(BT)

        clk = build_clock_features(h_f, l_f)
        cond_in = torch.cat([clk, sv_f], dim=1) if self.use_syn_cond else clk
        cond = self.cond_mlp(cond_in)

        fc = self.c_sattn(self.c_blk(self.c_stem(xc_f), cond))
        fc = self.c_tattn(fc.reshape(B, T, *fc.shape[1:]), valid_mask).reshape(BT, *fc.shape[1:])
        fc_wrf = F.grid_sample(fc, self.grid.expand(BT, -1, -1, -1), mode='bilinear', align_corners=True)

        x = torch.cat([
            fc_wrf,
            xf_f,
            self.static_norm.expand(BT, -1, -1, -1),
            self.spatial_map.expand(BT, -1, -1, -1),
        ], dim=1)
        x = F.pad(x, (2, 3, 1, 1), mode='replicate')  # 72x40

        e1 = self.e1(self.f_stem(x), cond)
        e2 = self.drop2d(self.e2(F.avg_pool2d(e1, 2), cond))
        e3 = self.drop2d(self.e3(F.avg_pool2d(e2, 2), cond))
        e3 = self.e3_t(e3.reshape(B, T, *e3.shape[1:]), valid_mask).reshape(BT, *e3.shape[1:])

        b = self.bot_s(self.bot1(F.avg_pool2d(e3, 2), cond))
        b = self.bot_t(b.reshape(B, T, *b.shape[1:]), valid_mask).reshape(BT, *b.shape[1:])
        b = self.drop2d(self.bot2(b, cond))

        d3 = self.u3(torch.cat([F.interpolate(b, size=e3.shape[2:], mode='bilinear', align_corners=False), e3], dim=1), cond)
        d2 = self.u2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1), cond)
        d1 = self.u1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1), cond)
        feat = d1[:, :, 1:-1, 2:-3]  # (BT, w1, 70, 35)

        out_rest = self.head_rest(feat)
        if self.dual_head:
            out_00 = self.head_00(feat)
            is00 = (h_f == 0).to(feat.dtype).view(BT, 1, 1, 1)
            out = is00 * out_00 + (1.0 - is00) * out_rest
        else:
            out = out_rest
        out = out.reshape(B, T, 4, 70, 35).permute(0, 1, 3, 4, 2)
        return out * self.s_scale


def group_into_day_tensors(xc, xf, sv, base, Y, times, valid_indices_global=None):
    """Group frame tensors into (D, 24, ...) calendar-day blocks with valid masks & reverse map."""
    times_str = [str(t) for t in times]
    days_order = []
    day_to_slots = {}
    for i, t in enumerate(times_str):
        d = t[:8]
        h = int(t[-2:])
        if d not in day_to_slots:
            day_to_slots[d] = {}
            days_order.append(d)
        day_to_slots[d][h] = i

    D = len(days_order)
    xc_d = np.zeros((D, 24, *xc.shape[1:]), dtype=np.float32)
    xf_d = np.zeros((D, 24, *xf.shape[1:]), dtype=np.float32)
    sv_d = np.zeros((D, 24, sv.shape[1]), dtype=np.float32)
    b_d = np.zeros((D, 24, 70, 35, 4), dtype=np.float32)
    y_d = np.zeros((D, 24, 70, 35, 4), dtype=np.float32) if Y is not None else None
    h_d = np.broadcast_to(np.arange(24, dtype=np.int64)[None, :], (D, 24)).copy()
    l_d = np.zeros((D, 24), dtype=np.float32)
    valid = np.zeros((D, 24), dtype=bool)
    rev_map = []  # list of (day_idx, hour_slot) in exact order of `times`

    for di, d in enumerate(days_order):
        slots = day_to_slots[d]
        avail_hs = sorted(slots.keys())
        first_h = avail_hs[0]
        for h in range(24):
            src_i = slots[h] if h in slots else slots[min(avail_hs, key=lambda q: abs(q - h))]
            valid[di, h] = (h in slots)
            xc_d[di, h] = xc[src_i]
            xf_d[di, h] = xf[src_i]
            sv_d[di, h] = sv[src_i]
            b_d[di, h] = base[src_i]
            l_d[di, h] = float(h - (0 if 0 in slots else first_h))
            if y_d is not None:
                y_d[di, h] = Y[src_i]

    for i, t in enumerate(times_str):
        di = days_order.index(t[:8])
        rev_map.append((di, int(t[-2:])))

    return {
        'xc': xc_d, 'xf': xf_d, 'sv': sv_d, 'base': b_d, 'y': y_d,
        'h': h_d, 'l': l_d, 'valid': valid, 'rev_map': rev_map,
    }


def build_st_daynet(cfg, grid, static_norm):
    return FullDaySTUNet(
        c_coarse=cfg['c_coarse'],
        c_fine=cfg['c_fine'],
        c_static=cfg['c_static'],
        syn_dim=cfg['syn_dim'],
        grid=grid,
        static_norm=static_norm,
        width=cfg.get('width', 32),
        coarse_w=cfg.get('coarse_w', 48),
        static_map_ch=cfg.get('static_map_ch', 8),
        drop_path=cfg.get('drop_path', 0.08),
        drop2d=cfg.get('drop2d', 0.10),
        use_sattn=cfg.get('use_sattn', False),
        use_syn_cond=cfg.get('use_syn_cond', False),
        causal_mode=cfg.get('causal_mode', False),
        dual_head=cfg.get('dual_head', True),
    )


def run_st_daynet(
    split='dev',
    seed=0,
    offsets=(-3, -2, -1, 0, 1, 2, 3),
    causal_mode=False,
    base_mode='xi',
    compact_feats=True,
    mse_mix=0.1,
    scored_boost=1.0,
    width=32,
    epochs=40,
    batch_days=2,
    grad_accum=1,
    lr=1.5e-3,
    wd=6e-2,
    noise_std=0.08,
    drop_path=0.08,
    drop2d=0.10,
    ema_decay=0.985,
    name='st_daynet',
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
    sfeat = build_static_features(st)
    tr_mask, va_mask, lim = get_split_masks(ts_tr, split)

    feats_tr = assemble_features_for_split(X_tr, ts_tr, sfeat, st, offsets=offsets, limite=lim, causal_mode=causal_mode, compact_feats=compact_feats)
    feats_ev = feats_tr if split == 'full' else assemble_features_for_split(X_tr, ts_tr, sfeat, st, offsets=offsets, limite=None, causal_mode=causal_mode, compact_feats=compact_feats)

    ridge_state = None
    if base_mode == 'xi':
        base_tr = feats_tr['Xi']
        base_ev = feats_ev['Xi']
    elif base_mode == 'ridge':
        _, ridge_state = fit_predict_ridge_baseline(feats_tr, Y_tr, tr_mask, {}, lam=40.0, residual_over_xi=True)
        base_tr = np.zeros_like(Y_tr)
        base_tr[tr_mask] = predict_ridge_from_state(feats_tr, tr_mask, ridge_state)
        base_ev = np.zeros_like(Y_tr)
        if va_mask.any():
            base_ev[va_mask] = predict_ridge_from_state(feats_ev, va_mask, ridge_state)
    else:
        raise ValueError(base_mode)

    c_mu, c_sd = compute_channel_stats(feats_tr['coarse'], tr_mask)
    f_mu, f_sd = compute_channel_stats(feats_tr['fine_dyn'], tr_mask)
    s_mu = feats_tr['syn_vec'][tr_mask].mean(axis=0, keepdims=True).astype(np.float32)
    s_sd = np.maximum(feats_tr['syn_vec'][tr_mask].std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    xc_tr = ((feats_tr['coarse'][tr_mask] - c_mu) / c_sd).astype(np.float32)
    xf_tr = ((feats_tr['fine_dyn'][tr_mask] - f_mu) / f_sd).astype(np.float32)
    sv_tr = ((feats_tr['syn_vec'][tr_mask] - s_mu) / s_sd).astype(np.float32)
    tr_days = group_into_day_tensors(xc_tr, xf_tr, sv_tr, base_tr[tr_mask], Y_tr[tr_mask], ts_tr[tr_mask])

    cfg = dict(
        c_coarse=int(xc_tr.shape[1]),
        c_fine=int(xf_tr.shape[1]),
        c_static=int(sfeat['norm'].shape[0]),
        syn_dim=int(sv_tr.shape[1]),
        width=int(width),
        coarse_w=48,
        static_map_ch=8,
        drop_path=float(drop_path),
        drop2d=float(drop2d),
        use_sattn=False,
        use_syn_cond=False,
        causal_mode=bool(causal_mode),
        compact_feats=bool(compact_feats),
        dual_head=True,
        offsets=list(offsets),
        base_mode=base_mode,
    )
    model = build_st_daynet(cfg, sfeat['grid'], sfeat['norm']).to(device)
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_days = len(tr_days['xc'])
    day_ids = np.arange(n_days)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    opt_steps_per_ep = math.ceil(math.ceil(n_days / batch_days) / grad_accum)
    total_steps = epochs * opt_steps_per_ep
    warmup_steps = min(2 * opt_steps_per_ep, total_steps // 5)

    def _lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    crit = KaggleMetricLoss(mse_mix=mse_mix, scored_boost=scored_boost).to(device)

    xc_t = torch.from_numpy(tr_days['xc'])
    xf_t = torch.from_numpy(tr_days['xf'])
    sv_t = torch.from_numpy(tr_days['sv'])
    b_t = torch.from_numpy(tr_days['base'])
    y_t = torch.from_numpy(tr_days['y'])
    h_t = torch.from_numpy(tr_days['h'])
    l_t = torch.from_numpy(tr_days['l'])
    v_t = torch.from_numpy(tr_days['valid'])

    total_bytes = sum(t.numel() * t.element_size() for t in (xc_t, xf_t, sv_t, b_t, y_t, h_t, l_t, v_t))
    if device == 'cuda':
        xc_t, sv_t, b_t, y_t = xc_t.to(device), sv_t.to(device), b_t.to(device), y_t.to(device)
        h_t, l_t, v_t = h_t.to(device), l_t.to(device), v_t.to(device)
        xf_t = xf_t.to(device) if total_bytes < 6e8 else xf_t.pin_memory()

    ema_params = list(ema_model.parameters())
    mod_params = list(model.parameters())

    for ep in range(epochs):
        model.train()
        rng.shuffle(day_ids)
        opt.zero_grad(set_to_none=True)
        ep_loss_t = torch.zeros((), device=device)
        n_b = 0
        batches = [day_ids[i:i + batch_days] for i in range(0, n_days, batch_days)]
        for bi, idx in enumerate(batches):
            idx_g = torch.as_tensor(idx, device=xc_t.device)
            idx_c = torch.as_tensor(idx, device=xf_t.device)
            xc = xc_t[idx_g].to(device, non_blocking=True)
            xf = xf_t[idx_c].to(device, non_blocking=True)
            sv = sv_t[idx_g].to(device, non_blocking=True)
            bb = b_t[idx_g].to(device, non_blocking=True)
            yy = y_t[idx_g].to(device, non_blocking=True)
            hh = h_t[idx_g].to(device, non_blocking=True)
            ll = l_t[idx_g].to(device, non_blocking=True)
            vm = v_t[idx_g].to(device, non_blocking=True)

            if noise_std > 0.0:
                xc = xc + noise_std * torch.randn_like(xc)
                xf = xf + noise_std * torch.randn_like(xf)

            resid = model(xc, xf, sv, hh, ll, vm)
            pred_all = (bb + resid)[vm]
            loss = crit(pred_all, yy[vm], hours_utc=hh[vm]) / float(grad_accum)
            loss.backward()
            ep_loss_t.add_(loss.detach() * float(grad_accum))
            n_b += 1

            if (bi + 1) % grad_accum == 0 or (bi + 1) == len(batches):
                torch.nn.utils.clip_grad_norm_(mod_params, 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                with torch.no_grad():
                    torch._foreach_mul_(ema_params, ema_decay)
                    torch._foreach_add_(ema_params, [p.detach() for p in mod_params], alpha=1.0 - ema_decay)

        if ep == 0 or (ep + 1) % 5 == 0 or ep == epochs - 1:
            el = time.time() - t0
            print(f'[{name} {split} s{seed}] ep {ep + 1}/{epochs} loss={float(ep_loss_t) / n_b:.4f} ({el:.1f}s, {el / (ep + 1):.2f}s/ep)', flush=True)

    ema_model.eval()
    lo_clip = Y_tr[tr_mask].min(axis=(0, 1, 2))
    hi_clip = Y_tr[tr_mask].max(axis=(0, 1, 2))

    out_info = {'lo_clip': lo_clip, 'hi_clip': hi_clip}
    if va_mask.any():
        xc_va = ((feats_ev['coarse'][va_mask] - c_mu) / c_sd).astype(np.float32)
        xf_va = ((feats_ev['fine_dyn'][va_mask] - f_mu) / f_sd).astype(np.float32)
        sv_va = ((feats_ev['syn_vec'][va_mask] - s_mu) / s_sd).astype(np.float32)
        va_days = group_into_day_tensors(xc_va, xf_va, sv_va, base_ev[va_mask], None, ts_tr[va_mask])

        pred_days = []
        with torch.inference_mode():
            for i in range(0, len(va_days['xc']), 2):
                r = ema_model(
                    torch.from_numpy(va_days['xc'][i:i + 2]).to(device),
                    torch.from_numpy(va_days['xf'][i:i + 2]).to(device),
                    torch.from_numpy(va_days['sv'][i:i + 2]).to(device),
                    torch.from_numpy(va_days['h'][i:i + 2]).to(device),
                    torch.from_numpy(va_days['l'][i:i + 2]).to(device),
                    torch.from_numpy(va_days['valid'][i:i + 2]).to(device),
                )
                pred_days.append(va_days['base'][i:i + 2] + r.cpu().numpy())
        pred_days = np.concatenate(pred_days, axis=0)
        pred_raw = np.stack([pred_days[di, hs] for di, hs in va_days['rev_map']], axis=0).astype(np.float32)
        pred_clip = np.clip(pred_raw, lo_clip, hi_clip).astype(np.float32)

        res = evaluate_predictions(pred_clip, Y_tr[va_mask], ts_tr[va_mask], label=f'{name}_{split}_s{seed}')
        dt = time.time() - t0
        print(format_eval(res), flush=True)
        notes = f'FullDaySTUNet base={base_mode},mix={mse_mix},win={offsets},w={width},ep={epochs}'
        log_experiment(os.path.join(AQUI, 'experiment_log.csv'), eval_to_log_row(res, split, dt, notes))
        out_info['res'] = res
        out_info['pred_raw'] = pred_raw
        if save_oof:
            oof_dir = os.path.join(AQUI, 'oof')
            os.makedirs(oof_dir, exist_ok=True)
            np.save(os.path.join(oof_dir, f'{name}_{split}_s{seed}.npy'), pred_raw)

    if save_ckpt:
        ckpt_dir = os.path.join(RAIZ, 'models', 'v4')
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f'{name}_{split}_s{seed}.pt')
        torch.save({
            'arch': 'FullDaySTUNet',
            'state_dict': {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in ema_model.state_dict().items()},
            'cfg': cfg,
            'norm': dict(c_mu=c_mu, c_sd=c_sd, f_mu=f_mu, f_sd=f_sd, s_mu=s_mu, s_sd=s_sd),
            'ridge_state': ridge_state,
            'lo_clip': lo_clip,
            'hi_clip': hi_clip,
            'seed': seed,
        }, ckpt_path)
        print(f'Saved checkpoint {ckpt_path}', flush=True)

    del model, ema_model, opt, sched, crit, xc_t, xf_t, sv_t, b_t, y_t, h_t, l_t, v_t
    if device == 'cuda':
        torch.cuda.empty_cache()

    return out_info


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nombre', default='st_daynet')
    ap.add_argument('--bloque', default='dev')
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--offsets', default='-3,-2,-1,0,1,2,3')
    ap.add_argument('--causal', action='store_true')
    ap.add_argument('--base_mode', default='xi', choices=['xi', 'ridge'])
    ap.add_argument('--mse_mix', type=float, default=0.1)
    ap.add_argument('--scored_boost', type=float, default=1.0)
    ap.add_argument('--width', type=int, default=32)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--save_oof', action='store_true')
    ap.add_argument('--save_ckpt', action='store_true')
    args = ap.parse_args()

    offs = tuple(int(x) for x in args.offsets.split(','))
    run_st_daynet(
        split=args.bloque,
        seed=args.semilla,
        offsets=offs,
        causal_mode=args.causal,
        base_mode=args.base_mode,
        mse_mix=args.mse_mix,
        scored_boost=args.scored_boost,
        width=args.width,
        epochs=args.epochs,
        name=args.nombre,
        save_oof=args.save_oof,
        save_ckpt=args.save_ckpt,
        data_dir=os.path.join(RAIZ, 'data'),
    )
