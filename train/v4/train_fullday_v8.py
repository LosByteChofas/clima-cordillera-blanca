"""Architecture: FullDayPhysNet v8 — 24-Hour Spatiotemporal U-Net + Temporal Transformer +
Full-Resolution Intra-Day Temporal Mixing (excluding 00 UTC) + Temporal Consistency Loss (dt).

Key architectural & physics upgrades over v4 FullDaySTUNet:
1. Full v8 (or v6) physical features with strict intra-day windowing.
2. Full-resolution 70x35 gated residual Temporal Conv1d (k=5) over hours 01..23 UTC,
   acting as an end-to-end learnable spatiotemporal smoother without leaking 00 UTC.
3. Split Thermodynamics (optionally differentiable Td -> RH Magnus-Tetens) vs Wind (U, V) heads.
4. Composite loss: KaggleMetricLoss + Intra-Day Temporal Difference Loss (h=1..23) + Wind Speed Loss.
5. AMP + EMA for ~60-80s/seed training on RTX 4060 Ti.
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
    format_eval,
    get_split_masks,
    load_raw_data,
    log_experiment,
)
from train.v4.features_v6 import assemble_features_v6, build_static_features_v6
from train.v4.features_v8 import assemble_features_v8, build_static_features_v8
from train.v4.train_st_daynet import FiLMRes2D, TemporalTransformerBlock, group_into_day_tensors
from train.v4.train_thermo_dew_v6 import _rh_from_td_t_torch, _td_from_rh_t_torch
from train.v4.trainer_base import SpatialSelfAttention, build_clock_features, make_group_norm


class FullResTemporalMixer(nn.Module):
    """Lightweight gated depthwise-separable Temporal Conv1d (k=5) over hours 01..23 UTC at 70x35."""
    def __init__(self, ch):
        super().__init__()
        self.norm = make_group_norm(ch)
        self.dw = nn.Conv1d(ch, ch, kernel_size=5, padding=2, groups=ch)
        self.pw = nn.Conv1d(ch, ch, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def forward(self, feat_bt):
        # feat_bt: (B, T=24, C, H, W)
        B, T, C, H, W = feat_bt.shape
        if T <= 2:
            return feat_bt
        # Only mix hours 1..T-1 so 00 UTC WRF reset never bleeds across midnight/spin-up
        sub = feat_bt[:, 1:]  # (B, T-1, C, H, W)
        sub_n = self.norm(sub.reshape(-1, C, H, W)).reshape(B, T - 1, C, H, W)
        # Reshape to (B*H*W, C, T-1)
        seq = sub_n.permute(0, 3, 4, 2, 1).reshape(B * H * W, C, T - 1)
        mixed = self.pw(F.gelu(self.dw(seq)))
        mixed = mixed.reshape(B, H, W, C, T - 1).permute(0, 4, 3, 1, 2)
        out_sub = sub + self.gamma.unsqueeze(1) * mixed
        return torch.cat([feat_bt[:, :1], out_sub], dim=1)


class FullDayPhysNet(nn.Module):
    def __init__(self, cfg, grid, static_norm):
        super().__init__()
        width = int(cfg.get('width', 36))
        coarse_w = int(cfg.get('coarse_w', 48))
        static_map_ch = int(cfg.get('static_map_ch', 8))
        drop_path = float(cfg.get('drop_path', 0.08))
        drop2d = float(cfg.get('drop2d', 0.12))
        self.dual_head = bool(cfg.get('dual_head', True))
        self.use_td_head = bool(cfg.get('use_td_head', False))

        self.register_buffer('grid', torch.as_tensor(grid, dtype=torch.float32))
        self.register_buffer('static_norm', torch.as_tensor(static_norm, dtype=torch.float32).unsqueeze(0))
        self.register_buffer('s_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 1, 4))

        cond_dim = 64
        self.cond_mlp = nn.Sequential(
            nn.Linear(32, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # Coarse 17x13 encoder + spatial & 24h temporal attention
        self.c_stem = nn.Sequential(nn.Conv2d(cfg['c_coarse'], coarse_w, 3, padding=1), make_group_norm(coarse_w), nn.SiLU())
        self.c_blk = FiLMRes2D(coarse_w, coarse_w, cond_dim)
        self.c_sattn = SpatialSelfAttention(coarse_w, 17, 13, heads=4)
        self.c_tattn = TemporalTransformerBlock(coarse_w, heads=4, causal=False)

        self.spatial_map = nn.Parameter(torch.zeros(1, static_map_ch, 70, 35))
        nn.init.trunc_normal_(self.spatial_map, std=0.02)

        in_fine = coarse_w + cfg['c_fine'] + cfg['c_static'] + static_map_ch
        w1 = width
        w2 = ((int(width * 1.5) + 7) // 8) * 8
        w3 = width * 2
        w4 = ((int(width * 2.5) + 7) // 8) * 8

        self.drop2d = nn.Dropout2d(drop2d) if drop2d > 0.0 else nn.Identity()
        self.f_stem = nn.Sequential(nn.Conv2d(in_fine, w1, 1), make_group_norm(w1), nn.SiLU())
        self.e1 = FiLMRes2D(w1, w1, cond_dim, drop_path=0.0)
        self.e2 = FiLMRes2D(w1, w2, cond_dim, drop_path=drop_path * 0.4)
        self.e3 = FiLMRes2D(w2, w3, cond_dim, drop_path=drop_path * 0.7)
        self.e3_t = TemporalTransformerBlock(w3, heads=4, causal=False)

        self.bot1 = FiLMRes2D(w3, w4, cond_dim, drop_path=drop_path)
        self.bot_s = SpatialSelfAttention(w4, 9, 5, heads=4)
        self.bot_t = TemporalTransformerBlock(w4, heads=4, causal=False)
        self.bot2 = FiLMRes2D(w4, w4, cond_dim, drop_path=drop_path)

        self.u3 = FiLMRes2D(w4 + w3, w3, cond_dim, drop_path=drop_path * 0.5)
        self.u2 = FiLMRes2D(w3 + w2, w2, cond_dim, drop_path=drop_path * 0.25)
        self.u1 = FiLMRes2D(w2 + w1, w1, cond_dim, drop_path=0.0)

        # Full-resolution temporal mixer over hours 01..23 UTC
        self.full_t_mixer = FullResTemporalMixer(w1)

        self.head_th_rest = nn.Conv2d(w1, 2, 1)
        self.head_uv_rest = nn.Conv2d(w1, 2, 1)
        for m in (self.head_th_rest, self.head_uv_rest):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        if self.dual_head:
            self.head_00 = nn.Conv2d(w1, 4, 1)
            nn.init.zeros_(self.head_00.weight)
            nn.init.zeros_(self.head_00.bias)

    def forward(self, xc_seq, xf_seq, sv_seq, h_seq, l_seq, valid_mask):
        B, T = xc_seq.shape[:2]
        BT = B * T
        xc_f = xc_seq.reshape(BT, *xc_seq.shape[2:])
        xf_f = xf_seq.reshape(BT, *xf_seq.shape[2:])
        h_f = h_seq.reshape(BT)
        l_f = l_seq.reshape(BT)

        cond = self.cond_mlp(build_clock_features(h_f, l_f))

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

        feat_bt = self.full_t_mixer(feat.reshape(B, T, -1, 70, 35))
        feat = feat_bt.reshape(BT, -1, 70, 35)

        out_rest = torch.cat([self.head_th_rest(feat), self.head_uv_rest(feat)], dim=1)
        if self.dual_head:
            out_00 = self.head_00(feat)
            is00 = (h_f == 0).to(feat.dtype).view(BT, 1, 1, 1)
            out = is00 * out_00 + (1.0 - is00) * out_rest
        else:
            out = out_rest
        out = out.reshape(B, T, 4, 70, 35).permute(0, 1, 3, 4, 2)
        return out * self.s_scale


def build_fullday_phys_net(cfg, grid, static_norm):
    return FullDayPhysNet(cfg, grid, static_norm)


def _apply_td_day(base_day, resid_day):
    td_gfs = _td_from_rh_t_torch(base_day[..., 0], base_day[..., 1])
    t_pred = base_day[..., 1] + resid_day[..., 1]
    td_pred = td_gfs + resid_day[..., 0] * 0.12
    rh_pred = torch.clamp(_rh_from_td_t_torch(td_pred, t_pred), 0.0, 100.0)
    return torch.stack([rh_pred, t_pred, base_day[..., 2] + resid_day[..., 2], base_day[..., 3] + resid_day[..., 3]], dim=-1)


def run_fullday_v8(
    split='dev',
    seed=0,
    feat_version='v8',
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    use_td_head=False,
    w_dt=0.10,
    w_speed=0.05,
    width=36,
    epochs=40,
    batch_days=2,
    lr=1.4e-3,
    wd=8e-2,
    noise_std=0.09,
    ema_decay=0.985,
    name='fullday_v8',
    save_oof=False,
    save_ckpt=False,
    data_dir=os.path.join(RAIZ, 'data'),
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
        sfeat = build_static_features_v8(st)
        _intra = (feat_version == 'v8')
        asm_fn = lambda *a, **kw: assemble_features_v8(*a, intra_day=_intra, **kw)
    elif feat_version == 'v6':
        sfeat = build_static_features_v6(st)
        asm_fn = assemble_features_v6
    else:
        sfeat = build_static_features(st)
        asm_fn = assemble_features_for_split

    tr_mask, va_mask, lim = get_split_masks(ts_tr, split)
    feats_tr = asm_fn(X_tr, ts_tr, sfeat, st, offsets=offsets, limite=lim, causal_mode=False, compact_feats=True)
    feats_ev = feats_tr if split == 'full' else asm_fn(X_tr, ts_tr, sfeat, st, offsets=offsets, limite=None, causal_mode=False, compact_feats=True)

    c_mu, c_sd = compute_channel_stats(feats_tr['coarse'], tr_mask)
    f_mu, f_sd = compute_channel_stats(feats_tr['fine_dyn'], tr_mask)
    s_mu = feats_tr['syn_vec'][tr_mask].mean(axis=0, keepdims=True).astype(np.float32)
    s_sd = np.maximum(feats_tr['syn_vec'][tr_mask].std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    xc_tr = ((feats_tr['coarse'][tr_mask] - c_mu) / c_sd).astype(np.float32)
    xf_tr = ((feats_tr['fine_dyn'][tr_mask] - f_mu) / f_sd).astype(np.float32)
    sv_tr = ((feats_tr['syn_vec'][tr_mask] - s_mu) / s_sd).astype(np.float32)
    tr_days = group_into_day_tensors(xc_tr, xf_tr, sv_tr, feats_tr['Xi'][tr_mask], Y_tr[tr_mask], ts_tr[tr_mask])

    cfg = dict(
        c_coarse=int(xc_tr.shape[1]),
        c_fine=int(xf_tr.shape[1]),
        c_static=int(sfeat['norm'].shape[0]),
        syn_dim=int(sv_tr.shape[1]),
        width=int(width),
        coarse_w=48,
        static_map_ch=8,
        drop_path=0.08,
        drop2d=0.12,
        dual_head=True,
        use_td_head=bool(use_td_head),
        offsets=list(offsets),
        base_mode='xi',
        compact_feats=True,
        feat_version=feat_version,
        causal_mode=False,
    )
    model = build_fullday_phys_net(cfg, sfeat['grid'], sfeat['norm']).to(device)
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_days = len(tr_days['xc'])
    day_ids = np.arange(n_days)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps_per_ep = math.ceil(n_days / batch_days)
    total_steps = epochs * steps_per_ep
    warmup_steps = min(2 * steps_per_ep, total_steps // 5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda stp: (stp + 1) / max(warmup_steps, 1) if stp < warmup_steps
        else 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * (stp - warmup_steps) / max(total_steps - warmup_steps, 1)))
    )
    crit = KaggleMetricLoss(mse_mix=0.0, scored_boost=1.0).to(device)
    s_t = torch.tensor(S_SCALE, dtype=torch.float32, device=device).view(1, 1, 1, 1, 4)
    scaler = torch.amp.GradScaler('cuda', init_scale=2**12, enabled=(device == 'cuda'))

    xc_t = torch.from_numpy(tr_days['xc']).to(device)
    xf_t = torch.from_numpy(tr_days['xf']).pin_memory()
    sv_t = torch.from_numpy(tr_days['sv']).to(device)
    b_t = torch.from_numpy(tr_days['base']).to(device)
    y_t = torch.from_numpy(tr_days['y']).to(device)
    h_t = torch.from_numpy(tr_days['h']).to(device)
    l_t = torch.from_numpy(tr_days['l']).to(device)
    v_t = torch.from_numpy(tr_days['valid']).to(device)

    ema_params = list(ema_model.parameters())
    mod_params = list(model.parameters())

    for ep in range(epochs):
        model.train()
        rng.shuffle(day_ids)
        ep_l = 0.0
        nb = 0
        for i in range(0, n_days, batch_days):
            idx = day_ids[i:i + batch_days]
            ig = torch.from_numpy(idx).to(device)
            xc = xc_t[ig] + noise_std * torch.randn_like(xc_t[ig])
            xf = xf_t[idx].to(device, non_blocking=True)
            xf = xf + noise_std * torch.randn_like(xf)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                res = model(xc, xf, sv_t[ig], h_t[ig], l_t[ig], v_t[ig]).float()
                pred = _apply_td_day(b_t[ig], res) if use_td_head else (b_t[ig] + res)
                vm = v_t[ig]
                loss = crit(pred[vm], y_t[ig][vm], hours_utc=h_t[ig][vm])

                # Intra-day temporal consistency loss on hours 1..23 (skipping 00->01 WRF reset)
                if w_dt > 0.0:
                    pair_ok = vm[:, 1:-1] & vm[:, 2:]
                    if pair_ok.any():
                        dp = (pred[:, 2:] - pred[:, 1:-1])[pair_ok]
                        dy = (y_t[ig][:, 2:] - y_t[ig][:, 1:-1])[pair_ok]
                        dt_loss = torch.sqrt(((dp - dy) / s_t.view(1, 1, 1, 4)).pow(2).mean(dim=(0, 1, 2)) + 1e-6).mean()
                        loss = loss + w_dt * dt_loss

                # Vector wind speed loss
                if w_speed > 0.0:
                    pv = pred[vm]
                    yv = y_t[ig][vm]
                    sp_p = torch.sqrt(pv[..., 2].pow(2) + pv[..., 3].pow(2) + 1e-4)
                    sp_y = torch.sqrt(yv[..., 2].pow(2) + yv[..., 3].pow(2) + 1e-4)
                    sp_loss = torch.sqrt(((sp_p - sp_y) / 2.38).pow(2).mean() + 1e-6)
                    loss = loss + w_speed * sp_loss

            old_s = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mod_params, 2.0)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_s:
                sched.step()
            with torch.no_grad():
                torch._foreach_mul_(ema_params, ema_decay)
                torch._foreach_add_(ema_params, [p.detach() for p in mod_params], alpha=1.0 - ema_decay)
            ep_l += float(loss.detach())
            nb += 1
        if ep == 0 or (ep + 1) % 10 == 0 or ep == epochs - 1:
            print(f'[{name} {split} s{seed}] ep {ep+1}/{epochs} loss={ep_l/max(nb,1):.4f} ({time.time()-t0:.1f}s)', flush=True)

    ema_model.eval()
    lo_clip = Y_tr[tr_mask].min(axis=(0, 1, 2))
    hi_clip = Y_tr[tr_mask].max(axis=(0, 1, 2))
    if va_mask.any():
        xc_va = ((feats_ev['coarse'][va_mask] - c_mu) / c_sd).astype(np.float32)
        xf_va = ((feats_ev['fine_dyn'][va_mask] - f_mu) / f_sd).astype(np.float32)
        sv_va = ((feats_ev['syn_vec'][va_mask] - s_mu) / s_sd).astype(np.float32)
        va_days = group_into_day_tensors(xc_va, xf_va, sv_va, feats_ev['Xi'][va_mask], None, ts_tr[va_mask])
        out_days = []
        with torch.inference_mode():
            for i in range(0, len(va_days['xc']), 2):
                r = ema_model(
                    torch.from_numpy(va_days['xc'][i:i + 2]).to(device),
                    torch.from_numpy(va_days['xf'][i:i + 2]).to(device),
                    torch.from_numpy(va_days['sv'][i:i + 2]).to(device),
                    torch.from_numpy(va_days['h'][i:i + 2]).to(device),
                    torch.from_numpy(va_days['l'][i:i + 2]).to(device),
                    torch.from_numpy(va_days['valid'][i:i + 2]).to(device),
                ).float()
                bb = torch.from_numpy(va_days['base'][i:i + 2]).to(device)
                p = _apply_td_day(bb, r) if use_td_head else (bb + r)
                out_days.append(p.cpu().numpy())
        pred_days = np.concatenate(out_days, axis=0)
        pred_raw = np.stack([pred_days[di, hs] for di, hs in va_days['rev_map']], axis=0).astype(np.float32)
        pred_clip = np.clip(pred_raw, lo_clip, hi_clip)
        res = evaluate_predictions(pred_clip, Y_tr[va_mask], ts_tr[va_mask], label=f'{name}_{split}_s{seed}')
        print(format_eval(res), flush=True)
        log_experiment(os.path.join(AQUI, 'experiment_log.csv'), eval_to_log_row(res, split, time.time() - t0, f'FullDayPhysNet fv={feat_version} td={use_td_head} dt={w_dt}'))
        if save_oof:
            oof_dir = os.path.join(AQUI, 'oof')
            os.makedirs(oof_dir, exist_ok=True)
            np.save(os.path.join(oof_dir, f'{name}_{split}_s{seed}.npy'), pred_raw)

    if save_ckpt:
        ckpt_dir = os.path.join(RAIZ, 'models', 'v4')
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f'{name}_{split}_s{seed}.pt')
        torch.save({
            'arch': 'FullDayPhysNet',
            'state_dict': {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in ema_model.state_dict().items()},
            'cfg': cfg,
            'norm': dict(c_mu=c_mu, c_sd=c_sd, f_mu=f_mu, f_sd=f_sd, s_mu=s_mu, s_sd=s_sd),
            'lo_clip': lo_clip,
            'hi_clip': hi_clip,
            'seed': seed,
        }, ckpt_path)
        print(f'Saved checkpoint {ckpt_path}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bloque', default='dev', choices=['dev', 'hold', 'full'])
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--feat_version', default='v8', choices=['v4', 'v6', 'v8', 'v8_cross'])
    ap.add_argument('--use_td_head', action='store_true')
    ap.add_argument('--w_dt', type=float, default=0.10)
    ap.add_argument('--w_speed', type=float, default=0.05)
    ap.add_argument('--width', type=int, default=36)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--name', default='fullday_v8')
    ap.add_argument('--save_oof', action='store_true')
    ap.add_argument('--save_ckpt', action='store_true')
    args = ap.parse_args()
    for s in [int(x) for x in args.seeds.split(',') if x.strip()]:
        run_fullday_v8(
            split=args.bloque,
            seed=s,
            feat_version=args.feat_version,
            use_td_head=args.use_td_head,
            w_dt=args.w_dt,
            w_speed=args.w_speed,
            width=args.width,
            epochs=args.epochs,
            name=args.name,
            save_oof=args.save_oof,
            save_ckpt=args.save_ckpt,
        )
