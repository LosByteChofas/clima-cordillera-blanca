"""Phase v15 Paradigm A & B: Dedicated High-Capacity Physics Specialists (ZERO syn_vec in FiLM!).

1) WindSpecialistNet (U, V ONLY — 64% of total competition error!):
   - High-capacity width=64 dual-scale dilated (d=1,2,4) + ConvNeXt 7x7 + multi-scale SpatialSelfAttention
     (17x13 coarse + 35x17 mid + 18x10 deep).
   - Predicts rotated Cordillera Blanca ridge-aligned wind residuals (dU_along_32deg, dU_cross_32deg)
     and rotates back to (U, V), matching Andean valley channeling & cross-barrier Foehn physics.
   - 100% of loss & gradients strictly on (U, V):
     0.5*(RMSE_U/S_U + RMSE_V/S_V) + WindSpeed RMSE + Divergence/Vorticity + Spatial Gradient loss.

2) ThermoSpecialistNet ((Td, T) -> RH ONLY!):
   - High-capacity width=56 dual-scale ConvNeXt-ResUNet + coarse/mid SpatialSelfAttention.
   - Exact differentiable Magnus-Tetens (Td, T) -> RH with 100% of loss & gradients strictly on (RH, T),
     eliminating noisy wind-gust gradient interference.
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

from train.v4.common import S_SCALE, evaluate_predictions, format_eval
from train.v4.train_thermo_dew_v6 import _rh_from_td_t_torch, _td_from_rh_t_torch
from train.v4.trainer_base import (
    DropPath,
    SpatialSelfAttention,
    build_clock_features,
    make_group_norm,
    prepare_frame_split_data,
)

# Cordillera Blanca axis (32 deg NW-SE): exact orthonormal rotation
_THETA = math.radians(32.0)
_COS32 = math.cos(_THETA)
_SIN32 = math.sin(_THETA)


class _SpecResBlock(nn.Module):
    def __init__(self, c, dilation=1, drop_path=0.0, drop2d=0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, bias=False),
            make_group_norm(c),
            nn.GELU(),
            nn.Dropout2d(drop2d) if drop2d > 0 else nn.Identity(),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            make_group_norm(c),
        )
        self.dp = DropPath(drop_path)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.dp(self.net(x)))


class _SpecConvNeXtBlock(nn.Module):
    def __init__(self, c, k=7, drop_path=0.0):
        super().__init__()
        self.dw = nn.Conv2d(c, c, k, padding=k // 2, groups=c)
        self.norm = make_group_norm(c)
        self.pw1 = nn.Conv2d(c, c * 2, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(c * 2, c, 1)
        self.gamma = nn.Parameter(1e-2 * torch.ones(1, c, 1, 1))
        self.dp = DropPath(drop_path)

    def forward(self, x):
        return x + self.dp(self.gamma * self.pw2(self.act(self.pw1(self.norm(self.dw(x))))))


class _DualScaleBackbone(nn.Module):
    """High-capacity multi-scale dual-grid backbone with pure clock FiLM (NO syn_vec!)."""
    def __init__(self, cfg, grid, static_norm):
        super().__init__()
        w = int(cfg.get('width', 64))
        cw = int(cfg.get('coarse_w', 64))
        sm_ch = int(cfg.get('static_map_ch', 12))
        dp = float(cfg.get('drop_path', 0.10))
        d2 = float(cfg.get('drop2d', 0.12))

        self.register_buffer('grid', torch.as_tensor(grid, dtype=torch.float32))
        self.register_buffer('static_norm', torch.as_tensor(static_norm, dtype=torch.float32).unsqueeze(0))
        self.spatial_map = nn.Parameter(torch.zeros(1, sm_ch, 70, 35))
        nn.init.trunc_normal_(self.spatial_map, std=0.02)

        # Coarse 17x13 encoder + global attention
        self.c_stem = nn.Sequential(nn.Conv2d(cfg['c_coarse'], cw, 3, padding=1, bias=False), make_group_norm(cw), nn.GELU())
        self.c_blk = nn.Sequential(
            _SpecResBlock(cw, dilation=1, drop_path=dp * 0.4, drop2d=d2 * 0.5),
            _SpecResBlock(cw, dilation=2, drop_path=dp * 0.4, drop2d=d2 * 0.5),
        )
        self.c_attn = SpatialSelfAttention(cw, 17, 13, heads=4)

        # Pure clock FiLM (32-dim -> NO syn_vec!)
        self.film1 = nn.Sequential(nn.Linear(32, w * 2), nn.GELU(), nn.Linear(w * 2, w * 2))
        w2 = ((int(w * 1.5) + 7) // 8) * 8
        self.film2 = nn.Sequential(nn.Linear(32, w2 * 2), nn.GELU(), nn.Linear(w2 * 2, w2 * 2))

        # Full-res 70x35 stem & encoder
        in_fine = cfg['c_fine'] + cfg['c_static'] + cw + sm_ch
        self.f_stem = nn.Sequential(nn.Conv2d(in_fine, w, 3, padding=1, bias=False), make_group_norm(w), nn.GELU())
        self.e1a = _SpecResBlock(w, dilation=1, drop_path=dp * 0.4, drop2d=d2 * 0.5)
        self.e1b = _SpecConvNeXtBlock(w, k=7, drop_path=dp * 0.6)

        # Mid scale (35x17) with ConvNeXt + SpatialSelfAttention
        self.down1 = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(w, w2, 1, bias=False), make_group_norm(w2), nn.GELU())
        self.e2a = _SpecResBlock(w2, dilation=2, drop_path=dp * 0.7, drop2d=d2 * 0.7)
        self.e2_attn = SpatialSelfAttention(w2, 35, 17, heads=4)

        # Deep scale (17x8) with global attention + dilated context
        self.down2 = nn.AvgPool2d(2)
        self.bot = nn.Sequential(
            _SpecResBlock(w2, dilation=1, drop_path=dp, drop2d=d2),
            SpatialSelfAttention(w2, 17, 8, heads=4),
            _SpecConvNeXtBlock(w2, k=5, drop_path=dp),
        )

        # Decoder with skip fusions
        self.u2 = nn.Sequential(
            nn.Conv2d(w2 * 2, w2, 1, bias=False), make_group_norm(w2), nn.GELU(),
            _SpecResBlock(w2, dilation=1, drop_path=dp * 0.5, drop2d=d2 * 0.5),
        )
        self.u1 = nn.Sequential(
            nn.Conv2d(w2 + w, w, 1, bias=False), make_group_norm(w), nn.GELU(),
            _SpecResBlock(w, dilation=2, drop_path=dp * 0.5, drop2d=d2 * 0.5),
            _SpecConvNeXtBlock(w, k=5, drop_path=dp * 0.5),
        )
        self.out_w = w

    def forward_features(self, x_coarse, x_fine, hours_utc, lead_00):
        B = x_coarse.shape[0]
        c = self.c_attn(self.c_blk(self.c_stem(x_coarse)))
        c_up = F.grid_sample(c, self.grid.expand(B, -1, -1, -1), mode='bilinear', align_corners=True)
        x = torch.cat([x_fine, self.static_norm.expand(B, -1, -1, -1), c_up, self.spatial_map.expand(B, -1, -1, -1)], dim=1)

        clk = build_clock_features(hours_utc, lead_00)
        g1, b1 = self.film1(clk).chunk(2, dim=-1)
        g2, b2 = self.film2(clk).chunk(2, dim=-1)

        e1 = self.f_stem(x)
        e1 = e1 * (1.0 + 0.25 * torch.tanh(g1).unsqueeze(-1).unsqueeze(-1)) + 0.25 * b1.unsqueeze(-1).unsqueeze(-1)
        e1 = self.e1b(self.e1a(e1))

        e2 = self.down1(e1)
        e2 = e2 * (1.0 + 0.25 * torch.tanh(g2).unsqueeze(-1).unsqueeze(-1)) + 0.25 * b2.unsqueeze(-1).unsqueeze(-1)
        e2 = self.e2_attn(self.e2a(e2))

        bot = self.bot(self.down2(e2))
        d2 = self.u2(torch.cat([F.interpolate(bot, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1))
        d1 = self.u1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1))
        return d1


class WindSpecialistNet(nn.Module):
    """Dedicated U, V high-capacity network with 32-deg Cordillera Blanca rotated wind parameterization."""
    def __init__(self, cfg, grid, static_norm):
        super().__init__()
        self.backbone = _DualScaleBackbone(cfg, grid, static_norm)
        w = self.backbone.out_w
        self.register_buffer('uv_scale', torch.tensor([S_SCALE[2], S_SCALE[3]], dtype=torch.float32).view(1, 2, 1, 1))
        self.head_rest = nn.Sequential(
            nn.Conv2d(w, w, 3, padding=1, bias=False), make_group_norm(w), nn.GELU(),
            nn.Conv2d(w, 2, 1),
        )
        self.head_00 = nn.Sequential(
            nn.Conv2d(w, w // 2, 3, padding=1, bias=False), make_group_norm(w // 2), nn.GELU(),
            nn.Conv2d(w // 2, 2, 1),
        )
        nn.init.zeros_(self.head_rest[-1].weight)
        nn.init.zeros_(self.head_rest[-1].bias)
        nn.init.zeros_(self.head_00[-1].weight)
        nn.init.zeros_(self.head_00[-1].bias)

    def forward(self, x_coarse, x_fine, syn_vec, hours_utc, lead_00):
        d1 = self.backbone.forward_features(x_coarse, x_fine, hours_utc, lead_00)
        is00 = (hours_utc == 0).float().view(-1, 1, 1, 1)
        rot_raw = (is00 * self.head_00(d1) + (1.0 - is00) * self.head_rest(d1)) * self.uv_scale
        # Inverse rotation from Cordillera Blanca (along_32deg, cross_32deg) -> (dU, dV)
        # Along = (-sin32, +cos32), Cross = (+cos32, +sin32)
        d_along = rot_raw[:, 0]
        d_cross = rot_raw[:, 1]
        du = -_SIN32 * d_along + _COS32 * d_cross
        dv =  _COS32 * d_along + _SIN32 * d_cross
        return torch.stack([du, dv], dim=-1)  # (B, 70, 35, 2)


class ThermoSpecialistNet(nn.Module):
    """Dedicated (Td, T) -> RH high-capacity network (exact Magnus-Tetens, ZERO wind interference)."""
    def __init__(self, cfg, grid, static_norm):
        super().__init__()
        self.backbone = _DualScaleBackbone(cfg, grid, static_norm)
        w = self.backbone.out_w
        self.register_buffer('rt_scale', torch.tensor([S_SCALE[0], S_SCALE[1]], dtype=torch.float32).view(1, 2, 1, 1))
        self.head_rest = nn.Sequential(
            nn.Conv2d(w, w, 3, padding=1, bias=False), make_group_norm(w), nn.GELU(),
            nn.Conv2d(w, 2, 1),
        )
        self.head_00 = nn.Sequential(
            nn.Conv2d(w, w // 2, 3, padding=1, bias=False), make_group_norm(w // 2), nn.GELU(),
            nn.Conv2d(w // 2, 2, 1),
        )
        nn.init.zeros_(self.head_rest[-1].weight)
        nn.init.zeros_(self.head_rest[-1].bias)
        nn.init.zeros_(self.head_00[-1].weight)
        nn.init.zeros_(self.head_00[-1].bias)

    def forward(self, x_coarse, x_fine, syn_vec, hours_utc, lead_00):
        d1 = self.backbone.forward_features(x_coarse, x_fine, hours_utc, lead_00)
        is00 = (hours_utc == 0).float().view(-1, 1, 1, 1)
        out = (is00 * self.head_00(d1) + (1.0 - is00) * self.head_rest(d1)) * self.rt_scale
        return out.permute(0, 2, 3, 1)  # (B, 70, 35, 2) -> [dTd_raw, dT]


def build_wind_specialist(cfg, grid, static_norm):
    return WindSpecialistNet(cfg, grid, static_norm)


def build_thermo_specialist(cfg, grid, static_norm):
    return ThermoSpecialistNet(cfg, grid, static_norm)


class WindOnlyPhysicsLoss(nn.Module):
    """100% focused U, V loss: competition normalized RMSE + vector speed + div/vort + spatial grad."""
    def __init__(self, spd_w=0.06, div_w=0.04, grad_w=0.03):
        super().__init__()
        self.register_buffer('s_uv', torch.tensor([S_SCALE[2], S_SCALE[3]], dtype=torch.float32))
        self.spd_w = spd_w
        self.div_w = div_w
        self.grad_w = grad_w

    def forward(self, pred_uv, targ_uv):
        # pred_uv, targ_uv: (B, H, W, 2)
        rmse = torch.sqrt(torch.mean((pred_uv - targ_uv) ** 2, dim=(0, 1, 2)) + 1e-8)
        base = 0.5 * torch.sum(rmse / self.s_uv)

        p_spd = torch.sqrt(pred_uv[..., 0] ** 2 + pred_uv[..., 1] ** 2 + 1e-6)
        t_spd = torch.sqrt(targ_uv[..., 0] ** 2 + targ_uv[..., 1] ** 2 + 1e-6)
        l_spd = torch.sqrt(torch.mean((p_spd - t_spd) ** 2) + 1e-8) / 2.5

        pu, pv = pred_uv[..., 0], pred_uv[..., 1]
        tu, tv = targ_uv[..., 0], targ_uv[..., 1]
        p_du_dx, p_du_dy = pu[:, :, 1:] - pu[:, :, :-1], pu[:, 1:, :] - pu[:, :-1, :]
        p_dv_dx, p_dv_dy = pv[:, :, 1:] - pv[:, :, :-1], pv[:, 1:, :] - pv[:, :-1, :]
        t_du_dx, t_du_dy = tu[:, :, 1:] - tu[:, :, :-1], tu[:, 1:, :] - tu[:, :-1, :]
        t_dv_dx, t_dv_dy = tv[:, :, 1:] - tv[:, :, :-1], tv[:, 1:, :] - tv[:, :-1, :]

        p_div = p_du_dx[:, :-1, :] + p_dv_dy[:, :, :-1]
        t_div = t_du_dx[:, :-1, :] + t_dv_dy[:, :, :-1]
        p_vrt = p_dv_dx[:, :-1, :] - p_du_dy[:, :, :-1]
        t_vrt = t_dv_dx[:, :-1, :] - t_du_dy[:, :, :-1]
        l_div = 0.5 * (
            torch.sqrt(torch.mean((p_div - t_div) ** 2) + 1e-8)
            + torch.sqrt(torch.mean((p_vrt - t_vrt) ** 2) + 1e-8)
        ) / 2.5

        l_grad = 0.25 * (
            torch.sqrt(torch.mean((p_du_dx - t_du_dx) ** 2) + 1e-8) / S_SCALE[2]
            + torch.sqrt(torch.mean((p_du_dy - t_du_dy) ** 2) + 1e-8) / S_SCALE[2]
            + torch.sqrt(torch.mean((p_dv_dx - t_dv_dx) ** 2) + 1e-8) / S_SCALE[3]
            + torch.sqrt(torch.mean((p_dv_dy - t_dv_dy) ** 2) + 1e-8) / S_SCALE[3]
        )
        return base + self.spd_w * l_spd + self.div_w * l_div + self.grad_w * l_grad


class ThermoOnlyPhysicsLoss(nn.Module):
    """100% focused RH, T loss + sharp elevation/valley spatial gradient preservation on T."""
    def __init__(self, grad_t_w=0.03):
        super().__init__()
        self.register_buffer('s_rt', torch.tensor([S_SCALE[0], S_SCALE[1]], dtype=torch.float32))
        self.grad_t_w = grad_t_w

    def forward(self, pred_rt, targ_rt):
        rmse = torch.sqrt(torch.mean((pred_rt - targ_rt) ** 2, dim=(0, 1, 2)) + 1e-8)
        base = 0.5 * torch.sum(rmse / self.s_rt)
        pt, tt = pred_rt[..., 1], targ_rt[..., 1]
        l_gt = 0.5 * (
            torch.sqrt(torch.mean(((pt[:, 1:, :] - pt[:, :-1, :]) - (tt[:, 1:, :] - tt[:, :-1, :])) ** 2) + 1e-8)
            + torch.sqrt(torch.mean(((pt[:, :, 1:] - pt[:, :, :-1]) - (tt[:, :, 1:] - tt[:, :, :-1])) ** 2) + 1e-8)
        ) / S_SCALE[1]
        return base + self.grad_t_w * l_gt


def train_specialist(
    kind='wind',  # 'wind' or 'thermo'
    split='dev',
    seed=0,
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    feat_version='v9b',
    base_mode='xi',
    causal_mode=False,
    width=64,
    coarse_w=64,
    epochs=42,
    batch_size=32,
    lr=1.0e-3,
    wd=8e-2,
    noise_std=0.09,
    ema_decay=0.992,
    name=None,
    save_oof=True,
    save_ckpt=False,
    bundle=None,
    data_dir=os.path.join(RAIZ, 'data'),
):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    t0 = time.time()

    if bundle is None:
        bundle = prepare_frame_split_data(
            split=split, offsets=offsets, causal_mode=causal_mode, base_mode=base_mode,
            compact_feats=True, feat_version=feat_version, recency_half_life=None, data_dir=data_dir,
        )
    sfeat = bundle['sfeat']
    mcfg = dict(
        c_coarse=int(bundle['xc_tr'].shape[1]),
        c_fine=int(bundle['xf_tr'].shape[1]),
        c_static=int(sfeat['norm'].shape[0]),
        syn_dim=int(bundle['sv_tr'].shape[1]),
        offsets=list(offsets),
        causal_mode=bool(causal_mode),
        base_mode=base_mode,
        compact_feats=True,
        feat_version=feat_version,
        width=width,
        coarse_w=coarse_w,
        static_map_ch=12,
        drop_path=0.10,
        drop2d=0.12,
    )
    if kind == 'wind':
        arch_name = 'WindSpecialistNet'
        model = WindSpecialistNet(mcfg, sfeat['grid'], sfeat['norm']).to(device)
        crit = WindOnlyPhysicsLoss().to(device)
    elif kind == 'thermo':
        arch_name = 'ThermoSpecialistNet'
        model = ThermoSpecialistNet(mcfg, sfeat['grid'], sfeat['norm']).to(device)
        crit = ThermoOnlyPhysicsLoss().to(device)
    else:
        raise ValueError(kind)

    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_tr = len(bundle['xc_tr'])
    steps_per_ep = math.ceil(n_tr / batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = min(2 * steps_per_ep, total_steps // 5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda stp: (stp + 1) / max(warmup_steps, 1) if stp < warmup_steps
        else 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * (stp - warmup_steps) / max(total_steps - warmup_steps, 1)))
    )
    scaler = torch.amp.GradScaler('cuda', init_scale=2**12, enabled=(device == 'cuda'))

    xc_t = torch.from_numpy(bundle['xc_tr']).to(device)
    xf_t = torch.from_numpy(bundle['xf_tr']).pin_memory()
    sv_t = torch.from_numpy(bundle['sv_tr']).to(device)
    h_t = torch.from_numpy(bundle['h_tr']).long().to(device)
    l_t = torch.from_numpy(bundle['l_tr']).float().to(device)
    b_t = torch.from_numpy(bundle['b_tr']).float().to(device)
    y_t = torch.from_numpy(bundle['y_tr']).float().to(device)

    ema_p = list(ema.parameters())
    mod_p = list(model.parameters())

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n_tr)
        pg, pc = torch.from_numpy(perm).to(device), torch.from_numpy(perm)
        ep_loss, nb = 0.0, 0
        for i in range(0, n_tr, batch_size):
            ig, ic = pg[i:i + batch_size], pc[i:i + batch_size]
            xc = xc_t[ig] + noise_std * torch.randn_like(xc_t[ig])
            xf = xf_t[ic].to(device, non_blocking=True)
            xf = xf + noise_std * torch.randn_like(xf)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                res = model(xc, xf, sv_t[ig], h_t[ig], l_t[ig]).float()
                bb = b_t[ig]
                if kind == 'wind':
                    pred_uv = bb[..., 2:4] + res
                    loss = crit(pred_uv, y_t[ig][..., 2:4])
                else:
                    td_base = _td_from_rh_t_torch(bb[..., 0], bb[..., 1])
                    td_pred = td_base + res[..., 0] * 0.12
                    t_pred = bb[..., 1] + res[..., 1]
                    rh_pred = torch.clamp(_rh_from_td_t_torch(td_pred, t_pred), 0.0, 100.0)
                    pred_rt = torch.stack([rh_pred, t_pred], dim=-1)
                    loss = crit(pred_rt, y_t[ig][..., 0:2])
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
        if (ep + 1) in (1, 15, 30, epochs):
            print(f'[{name or kind} {split} s{seed}] ep {ep+1}/{epochs} loss={ep_loss/nb:.4f} ({time.time()-t0:.1f}s)', flush=True)

    run_name = name or f'{kind}_spec_{feat_version}'
    res_eval = None
    if bundle['va_mask'].any():
        ema.eval()
        xc_ev = torch.from_numpy(bundle['xc_va'])
        xf_ev = torch.from_numpy(bundle['xf_va'])
        sv_ev = torch.from_numpy(bundle['sv_va'])
        h_ev = torch.from_numpy(bundle['h_va']).long()
        l_ev = torch.from_numpy(bundle['l_va']).float()
        b_ev = bundle['b_va']
        preds = []
        with torch.inference_mode():
            for i in range(0, len(xc_ev), 64):
                r = ema(
                    xc_ev[i:i + 64].to(device), xf_ev[i:i + 64].to(device),
                    sv_ev[i:i + 64].to(device), h_ev[i:i + 64].to(device), l_ev[i:i + 64].to(device),
                ).float()
                bb = torch.from_numpy(b_ev[i:i + 64]).to(device)
                full4 = bb.clone()
                if kind == 'wind':
                    full4[..., 2:4] = bb[..., 2:4] + r
                else:
                    td_base = _td_from_rh_t_torch(bb[..., 0], bb[..., 1])
                    td_pred = td_base + r[..., 0] * 0.12
                    t_pred = bb[..., 1] + r[..., 1]
                    rh_pred = torch.clamp(_rh_from_td_t_torch(td_pred, t_pred), 0.0, 100.0)
                    full4[..., 0] = rh_pred
                    full4[..., 1] = t_pred
                preds.append(full4.cpu().numpy())
        pred_ev = np.clip(np.concatenate(preds, axis=0), bundle['lo_clip'], bundle['hi_clip']).astype(np.float32)
        res_eval = evaluate_predictions(pred_ev, bundle['y_va'], bundle['ts_va'], label=f'{run_name}_{split}_s{seed}')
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
            'arch': arch_name,
            'state_dict': {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in ema.state_dict().items()},
            'cfg': mcfg,
            'norm': bundle['norm'],
            'ridge_state': bundle['ridge_state'],
            'hbias_map': bundle['hbias_map'],
            'lo_clip': bundle['lo_clip'],
            'hi_clip': bundle['hi_clip'],
        }, ckpt_path)
        print(f'Saved checkpoint {ckpt_path}', flush=True)
    return res_eval
