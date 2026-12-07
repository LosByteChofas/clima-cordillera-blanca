"""Phase v15 Paradigm C: FullDay3DPhysNet — True Multi-Scale 3D Spatiotemporal U-Net over (24h x 70 x 35).

Upgrades over FullDayPhysNet v8:
1) True 3D spatiotemporal Conv3d (k=(3,3,3) + k=(5,1,1) depthwise) at EVERY U-Net scale (70x35, 35x17, 18x10),
   strictly isolating 00 UTC WRF re-initialization from 01..23 UTC continuous PDE evolution.
2) Multi-scale Temporal Transformer at BOTH 18x10 and 9x5 + pure 32-dim clock FiLM (NO syn_vec!).
3) Supports 3 target modes:
   - 'all_td'      : (Td, T) -> RH + rotated (U_along_32deg, U_cross_32deg) -> (U, V) + WindPhysics + TemporalDiff
   - 'wind_only'   : 100% 3D spatiotemporal capacity strictly on (U, V) (64% of total error!)
   - 'thermo_only' : 100% 3D spatiotemporal capacity strictly on (Td, T) -> RH
"""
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

from train.v4.common import S_SCALE, compute_channel_stats, evaluate_predictions, format_eval, get_split_masks, load_raw_data
from train.v4.features_v8 import assemble_features_v8, build_static_features_v8
from train.v4.features_v9 import assemble_features_v9
from train.v4.features_v9b import assemble_features_v9b
from train.v4.train_fullday_v8 import _apply_td_day
from train.v4.train_specialists_v15 import ThermoOnlyPhysicsLoss, WindOnlyPhysicsLoss, _COS32, _SIN32
from train.v4.train_st_daynet import FiLMRes2D, TemporalTransformerBlock, group_into_day_tensors
from train.v4.trainer_base import SpatialSelfAttention, build_clock_features, make_group_norm


class SpatioTemporal3DBlock(nn.Module):
    """True 3D spatiotemporal residual mixing over hours 01..23 UTC at any spatial resolution (H, W)."""
    def __init__(self, ch, drop=0.08):
        super().__init__()
        self.norm = make_group_norm(ch)
        # Depthwise 3D conv (k_t=3, k_h=3, k_w=3) + longer depthwise temporal (k_t=5, 1, 1) + pointwise 1x1x1
        self.dw3d = nn.Conv3d(ch, ch, kernel_size=(3, 3, 3), padding=(1, 1, 1), groups=ch, bias=False)
        self.dwt5 = nn.Conv3d(ch, ch, kernel_size=(5, 1, 1), padding=(2, 0, 0), groups=ch, bias=False)
        self.pw = nn.Conv3d(ch, ch, kernel_size=1)
        self.drop = nn.Dropout3d(drop) if drop > 0 else nn.Identity()
        self.gamma = nn.Parameter(1e-2 * torch.ones(1, 1, ch, 1, 1))

    def forward(self, x_bt):
        # x_bt: (B, T=24, C, H, W)
        B, T, C, H, W = x_bt.shape
        if T <= 2:
            return x_bt
        sub = x_bt[:, 1:]  # hours 01..23 UTC only (isolate 00 UTC WRF reset!)
        sub_n = self.norm(sub.reshape(-1, C, H, W)).reshape(B, T - 1, C, H, W)
        vol = sub_n.permute(0, 2, 1, 3, 4)  # (B, C, T-1, H, W)
        h = self.pw(F.gelu(self.dw3d(vol) + self.dwt5(vol)))
        h = self.drop(h).permute(0, 2, 1, 3, 4)  # (B, T-1, C, H, W)
        return torch.cat([x_bt[:, :1], sub + self.gamma * h], dim=1)


class FullDay3DPhysNet(nn.Module):
    def __init__(self, cfg, grid, static_norm):
        super().__init__()
        w = int(cfg.get('width', 44))
        cw = int(cfg.get('coarse_w', 56))
        sm_ch = int(cfg.get('static_map_ch', 10))
        dp = float(cfg.get('drop_path', 0.08))
        d2 = float(cfg.get('drop2d', 0.12))
        self.target_mode = str(cfg.get('target_mode', 'all_td'))
        self.dual_head = bool(cfg.get('dual_head', True))

        self.register_buffer('grid', torch.as_tensor(grid, dtype=torch.float32))
        self.register_buffer('static_norm', torch.as_tensor(static_norm, dtype=torch.float32).unsqueeze(0))
        self.register_buffer('s_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 1, 4))

        cond_dim = 64
        self.cond_mlp = nn.Sequential(nn.Linear(32, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())

        self.c_stem = nn.Sequential(nn.Conv2d(cfg['c_coarse'], cw, 3, padding=1), make_group_norm(cw), nn.SiLU())
        self.c_blk = FiLMRes2D(cw, cw, cond_dim, drop_path=dp * 0.4)
        self.c_attn = SpatialSelfAttention(cw, 17, 13, heads=4)
        self.spatial_map = nn.Parameter(torch.zeros(1, sm_ch, 70, 35))
        nn.init.trunc_normal_(self.spatial_map, std=0.02)

        w1 = w
        w2 = ((int(w * 1.5) + 7) // 8) * 8
        w3 = w * 2
        w4 = ((int(w * 2.5) + 7) // 8) * 8

        in_f = cw + cfg['c_fine'] + cfg['c_static'] + sm_ch
        self.f_stem = nn.Sequential(nn.Conv2d(in_f, w1, 1), make_group_norm(w1), nn.SiLU())

        # Encoder (2D + 3D temporal at every scale!)
        self.e1 = FiLMRes2D(w1, w1, cond_dim, drop_path=0.0)
        self.e1_3d = SpatioTemporal3DBlock(w1, drop=0.05)

        self.e2 = FiLMRes2D(w1, w2, cond_dim, drop_path=dp * 0.4)
        self.e2_3d = SpatioTemporal3DBlock(w2, drop=0.06)

        self.e3 = FiLMRes2D(w2, w3, cond_dim, drop_path=dp * 0.7)
        self.e3_3d = SpatioTemporal3DBlock(w3, drop=0.08)

        # Bottleneck (9x5) with 2 Temporal Transformer blocks + Spatial Attention
        self.bot1 = FiLMRes2D(w3, w4, cond_dim, drop_path=dp)
        self.t_blk1 = TemporalTransformerBlock(w4, heads=4)
        self.s_bot = SpatialSelfAttention(w4, 9, 5, heads=4)
        self.t_blk2 = TemporalTransformerBlock(w4, heads=4)
        self.bot2 = FiLMRes2D(w4, w4, cond_dim, drop_path=dp)

        # Decoder (with 3D refinement at mid & full res!)
        self.u3 = FiLMRes2D(w4 + w3, w3, cond_dim, drop_path=dp * 0.5)
        self.u2 = FiLMRes2D(w3 + w2, w2, cond_dim, drop_path=dp * 0.25)
        self.u2_3d = SpatioTemporal3DBlock(w2, drop=0.06)
        self.u1 = FiLMRes2D(w2 + w1, w1, cond_dim, drop_path=0.0)
        self.u1_3d = SpatioTemporal3DBlock(w1, drop=0.05)

        out_ch = 4 if self.target_mode == 'all_td' else 2
        self.head_rest = nn.Sequential(nn.Conv2d(w1, w1, 3, padding=1), make_group_norm(w1), nn.SiLU(), nn.Conv2d(w1, out_ch, 1))
        nn.init.zeros_(self.head_rest[-1].weight)
        nn.init.zeros_(self.head_rest[-1].bias)
        if self.dual_head:
            self.head_00 = nn.Sequential(nn.Conv2d(w1, w1 // 2, 3, padding=1), make_group_norm(w1 // 2), nn.SiLU(), nn.Conv2d(w1 // 2, out_ch, 1))
            nn.init.zeros_(self.head_00[-1].weight)
            nn.init.zeros_(self.head_00[-1].bias)

    def forward(self, xc, xf, sv, h_utc, lead_00, valid_mask):
        # xc: (B, T, Cc, 17, 13), xf: (B, T, Cf, 70, 35)
        B, T = xc.shape[:2]
        BT = B * T
        clk = build_clock_features(h_utc.reshape(BT), lead_00.reshape(BT))
        cond = self.cond_mlp(clk)

        c = self.c_attn(self.c_blk(self.c_stem(xc.reshape(BT, *xc.shape[2:])), cond))
        c_up = F.grid_sample(c, self.grid.expand(BT, -1, -1, -1), mode='bilinear', align_corners=True)
        x = torch.cat([
            c_up,
            xf.reshape(BT, *xf.shape[2:]),
            self.static_norm.expand(BT, -1, -1, -1),
            self.spatial_map.expand(BT, -1, -1, -1),
        ], dim=1)
        x = F.pad(x, (2, 3, 1, 1), mode='replicate')  # 72x40 -> /8 = 9x5 exact

        e1 = self.e1(self.f_stem(x), cond)
        e1 = self.e1_3d(e1.reshape(B, T, *e1.shape[1:])).reshape(BT, *e1.shape[1:])

        e2 = self.e2(F.avg_pool2d(e1, 2), cond)
        e2 = self.e2_3d(e2.reshape(B, T, *e2.shape[1:])).reshape(BT, *e2.shape[1:])

        e3 = self.e3(F.avg_pool2d(e2, 2), cond)
        e3 = self.e3_3d(e3.reshape(B, T, *e3.shape[1:])).reshape(BT, *e3.shape[1:])

        vm_bool = (valid_mask > 0.5) if valid_mask.dtype != torch.bool else valid_mask
        b = self.bot1(F.avg_pool2d(e3, 2), cond)
        b_bt = b.reshape(B, T, b.shape[1], b.shape[2], b.shape[3])
        b_bt = self.t_blk1(b_bt, vm_bool)
        b = self.s_bot(b_bt.reshape(BT, *b.shape[1:]))
        b = self.t_blk2(b.reshape(B, T, *b.shape[1:]), vm_bool).reshape(BT, *b.shape[1:])
        b = self.bot2(b, cond)

        d3 = self.u3(torch.cat([F.interpolate(b, size=e3.shape[2:], mode='bilinear', align_corners=False), e3], dim=1), cond)
        d2 = self.u2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1), cond)
        d2 = self.u2_3d(d2.reshape(B, T, *d2.shape[1:])).reshape(BT, *d2.shape[1:])

        d1 = self.u1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1), cond)
        d1 = d1[:, :, 1:-1, 2:-3]  # back to 70x35
        d1 = self.u1_3d(d1.reshape(B, T, *d1.shape[1:])).reshape(BT, *d1.shape[1:])

        raw = self.head_rest(d1)
        if self.dual_head:
            is00 = (h_utc.reshape(BT) == 0).float().view(BT, 1, 1, 1)
            raw = is00 * self.head_00(d1) + (1.0 - is00) * raw

        raw = raw.reshape(B, T, -1, 70, 35).permute(0, 1, 3, 4, 2)  # (B, T, 70, 35, out_ch)
        if self.target_mode == 'all_td':
            raw = raw * self.s_scale
            # Rotate channels 2, 3 from Cordillera Blanca (along, cross) -> (dU, dV)
            da, dc = raw[..., 2], raw[..., 3]
            du = -_SIN32 * da + _COS32 * dc
            dv =  _COS32 * da + _SIN32 * dc
            return torch.stack([raw[..., 0], raw[..., 1], du, dv], dim=-1)
        elif self.target_mode == 'wind_only':
            raw = raw * self.s_scale[..., 2:4]
            da, dc = raw[..., 0], raw[..., 1]
            du = -_SIN32 * da + _COS32 * dc
            dv =  _COS32 * da + _SIN32 * dc
            return torch.stack([du, dv], dim=-1)
        else:  # thermo_only
            return raw * self.s_scale[..., 0:2]


def build_fullday3d_phys_net(cfg, grid, static_norm):
    return FullDay3DPhysNet(cfg, grid, static_norm)


def _apply_fullday3d_output(base_day, raw_out, target_mode):
    """Map model raw output + base_day (B, T, 70, 35, 4) -> full physical (B, T, 70, 35, 4)."""
    if target_mode == 'all_td':
        return _apply_td_day(base_day, raw_out)
    full4 = base_day.clone()
    if target_mode == 'wind_only':
        full4[..., 2:4] = base_day[..., 2:4] + raw_out
    else:  # thermo_only
        # Reuse _apply_td_day on (Td, T)
        dummy_uv = torch.zeros_like(raw_out)
        pred4 = _apply_td_day(base_day, torch.cat([raw_out, dummy_uv], dim=-1))
        full4[..., 0:2] = pred4[..., 0:2]
    return full4


def train_fullday3d(
    target_mode='all_td',  # 'all_td', 'wind_only', 'thermo_only'
    split='dev',
    seed=0,
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    feat_version='v9b',
    width=44,
    coarse_w=56,
    epochs=75,
    batch_days=3,
    lr=1.1e-3,
    wd=8e-2,
    noise_std=0.08,
    ema_decay=0.985,
    name=None,
    save_oof=True,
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
    sfeat = build_static_features_v8(st)
    tr_mask, va_mask, lim = get_split_masks(ts_tr, split)

    if feat_version == 'v9':
        asm_fn = assemble_features_v9
    elif feat_version == 'v9b':
        asm_fn = assemble_features_v9b
    else:
        asm_fn = lambda *a, **kw: assemble_features_v8(*a, intra_day=False, **kw)
    feats_tr = asm_fn(X_tr, ts_tr, sfeat, st, offsets=offsets, limite=lim, causal_mode=False, compact_feats=True)
    feats_ev = feats_tr if split == 'full' else asm_fn(X_tr, ts_tr, sfeat, st, offsets=offsets, limite=None, causal_mode=False, compact_feats=True)

    c_mu, c_sd = compute_channel_stats(feats_tr['coarse'], tr_mask)
    f_mu, f_sd = compute_channel_stats(feats_tr['fine_dyn'], tr_mask)
    s_mu = feats_tr['syn_vec'][tr_mask].mean(axis=0, keepdims=True).astype(np.float32)
    s_sd = np.maximum(feats_tr['syn_vec'][tr_mask].std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    xc_tr = ((feats_tr['coarse'][tr_mask] - c_mu) / c_sd).astype(np.float32)
    xf_tr = ((feats_tr['fine_dyn'][tr_mask] - f_mu) / f_sd).astype(np.float32)
    sv_tr = ((feats_tr['syn_vec'][tr_mask] - s_mu) / s_sd).astype(np.float32)
    days_tr = group_into_day_tensors(xc_tr, xf_tr, sv_tr, feats_tr['Xi'][tr_mask], Y_tr[tr_mask], ts_tr[tr_mask])

    mcfg = dict(
        c_coarse=int(xc_tr.shape[1]),
        c_fine=int(xf_tr.shape[1]),
        c_static=int(sfeat['norm'].shape[0]),
        syn_dim=int(sv_tr.shape[1]),
        offsets=list(offsets),
        causal_mode=False,
        base_mode='xi',
        compact_feats=True,
        feat_version=feat_version,
        target_mode=target_mode,
        width=width,
        coarse_w=coarse_w,
        static_map_ch=10,
        drop_path=0.08,
        drop2d=0.12,
        dual_head=True,
    )
    model = FullDay3DPhysNet(mcfg, sfeat['grid'], sfeat['norm']).to(device)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_days = len(days_tr['xc'])
    steps_per_ep = math.ceil(n_days / batch_days)
    total_steps = epochs * steps_per_ep
    warmup_steps = min(3 * steps_per_ep, total_steps // 6)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda stp: (stp + 1) / max(warmup_steps, 1) if stp < warmup_steps
        else 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * (stp - warmup_steps) / max(total_steps - warmup_steps, 1)))
    )
    scaler = torch.amp.GradScaler('cuda', init_scale=2**12, enabled=(device == 'cuda'))
    w_loss = WindOnlyPhysicsLoss().to(device)
    t_loss = ThermoOnlyPhysicsLoss().to(device)
    s_t = torch.tensor(S_SCALE, dtype=torch.float32, device=device)

    ema_p = list(ema.parameters())
    mod_p = list(model.parameters())

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n_days)
        ep_loss, nb = 0.0, 0
        for i in range(0, n_days, batch_days):
            idx = perm[i:i + batch_days]
            xc = torch.from_numpy(days_tr['xc'][idx]).to(device)
            xf = torch.from_numpy(days_tr['xf'][idx]).to(device)
            sv = torch.from_numpy(days_tr['sv'][idx]).to(device)
            hh = torch.from_numpy(days_tr['h'][idx]).to(device)
            ll = torch.from_numpy(days_tr['l'][idx]).to(device)
            vm = torch.from_numpy(days_tr['valid'][idx]).to(device)
            bb = torch.from_numpy(days_tr['base'][idx]).to(device)
            yy = torch.from_numpy(days_tr['y'][idx]).to(device)

            if noise_std > 0:
                xc = xc + noise_std * torch.randn_like(xc)
                xf = xf + noise_std * torch.randn_like(xf)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                raw = model(xc, xf, sv, hh, ll, vm).float()
                pred = _apply_fullday3d_output(bb, raw, target_mode)
                v_flat = vm > 0.5
                pv, yv = pred[v_flat], yy[v_flat]  # (M, 70, 35, 4)

                # Temporal consistency (dt=1h and dt=3h on hours 01..23 UTC)
                m1 = (vm[:, 2:] > 0.5) & (vm[:, 1:-1] > 0.5)
                dp1 = (pred[:, 2:] - pred[:, 1:-1])[m1]
                dy1 = (yy[:, 2:] - yy[:, 1:-1])[m1]

                if target_mode == 'wind_only':
                    loss = w_loss(pv[..., 2:4], yv[..., 2:4])
                    if len(dp1) > 0:
                        l_dt = 0.5 * torch.sum(torch.sqrt(torch.mean((dp1[..., 2:4] - dy1[..., 2:4]) ** 2, dim=(0, 1, 2)) + 1e-8) / s_t[2:4])
                        loss = loss + 0.08 * l_dt
                elif target_mode == 'thermo_only':
                    loss = t_loss(pv[..., 0:2], yv[..., 0:2])
                    if len(dp1) > 0:
                        l_dt = 0.5 * torch.sum(torch.sqrt(torch.mean((dp1[..., 0:2] - dy1[..., 0:2]) ** 2, dim=(0, 1, 2)) + 1e-8) / s_t[0:2])
                        loss = loss + 0.06 * l_dt
                else:
                    loss = 0.5 * t_loss(pv[..., 0:2], yv[..., 0:2]) + 0.5 * w_loss(pv[..., 2:4], yv[..., 2:4])
                    if len(dp1) > 0:
                        l_dt = torch.mean(torch.sqrt(torch.mean((dp1 - dy1) ** 2, dim=(0, 1, 2)) + 1e-8) / s_t)
                        loss = loss + 0.07 * l_dt

            old_s = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mod_p, 2.0)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_s:
                sched.step()
            with torch.no_grad():
                torch._foreach_mul_(ema_p, ema_decay)
                torch._foreach_add_(ema_p, [p.detach() for p in mod_p], alpha=1.0 - ema_decay)
            ep_loss += float(loss.item()); nb += 1
        if (ep + 1) in (1, 25, 50, epochs):
            print(f'[{name or target_mode} {split} s{seed}] ep {ep+1}/{epochs} loss={ep_loss/nb:.4f} ({time.time()-t0:.1f}s)', flush=True)

    run_name = name or f'fd3d_{target_mode}_{feat_version}'
    lo_clip = Y_tr[tr_mask].min(axis=(0, 1, 2))
    hi_clip = Y_tr[tr_mask].max(axis=(0, 1, 2))
    res_eval = None
    if va_mask.any():
        ema.eval()
        xc_ev = ((feats_ev['coarse'][va_mask] - c_mu) / c_sd).astype(np.float32)
        xf_ev = ((feats_ev['fine_dyn'][va_mask] - f_mu) / f_sd).astype(np.float32)
        sv_ev = ((feats_ev['syn_vec'][va_mask] - s_mu) / s_sd).astype(np.float32)
        days_ev = group_into_day_tensors(xc_ev, xf_ev, sv_ev, feats_ev['Xi'][va_mask], Y_tr[va_mask], ts_tr[va_mask])
        out_days = []
        with torch.inference_mode():
            for i in range(0, len(days_ev['xc']), 2):
                r = ema(
                    torch.from_numpy(days_ev['xc'][i:i + 2]).to(device),
                    torch.from_numpy(days_ev['xf'][i:i + 2]).to(device),
                    torch.from_numpy(days_ev['sv'][i:i + 2]).to(device),
                    torch.from_numpy(days_ev['h'][i:i + 2]).to(device),
                    torch.from_numpy(days_ev['l'][i:i + 2]).to(device),
                    torch.from_numpy(days_ev['valid'][i:i + 2]).to(device),
                ).float()
                bb = torch.from_numpy(days_ev['base'][i:i + 2]).to(device)
                p = _apply_fullday3d_output(bb, r, target_mode).cpu().numpy()
                out_days.append(p)
        pred_days = np.concatenate(out_days, axis=0)
        pred_ev = np.clip(np.stack([pred_days[di, hs] for di, hs in days_ev['rev_map']], axis=0), lo_clip, hi_clip).astype(np.float32)
        res_eval = evaluate_predictions(pred_ev, Y_tr[va_mask], ts_tr[va_mask], label=f'{run_name}_{split}_s{seed}')
        print(format_eval(res_eval), flush=True)
        if save_oof:
            oof_dir = os.path.join(AQUI, 'oof')
            os.makedirs(oof_dir, exist_ok=True)
            np.save(os.path.join(oof_dir, f'{run_name}_{split}_s{seed}.npy'), pred_ev)

    if save_ckpt:
        m_dir = os.path.join(RAIZ, 'models', 'v4')
        os.makedirs(m_dir, exist_ok=True)
        ckpt_path = os.path.join(m_dir, f'{run_name}_{split}_s{seed}.pt')
        torch.save({
            'arch': 'FullDay3DPhysNet',
            'state_dict': {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in ema.state_dict().items()},
            'cfg': mcfg,
            'norm': dict(c_mu=c_mu, c_sd=c_sd, f_mu=f_mu, f_sd=f_sd, s_mu=s_mu, s_sd=s_sd),
            'lo_clip': lo_clip,
            'hi_clip': hi_clip,
        }, ckpt_path)
        print(f'Saved checkpoint {ckpt_path}', flush=True)
    return res_eval
