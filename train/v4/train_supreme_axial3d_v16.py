"""Phase v16 Crown Jewel: SupremeAxial3DNet — Continuous 36h Overlapping Spatiotemporal
Axial-Attention + 3D Conv U-Net over (36h x 70 x 35) with ZERO syn_vec in FiLM!

Key breakthroughs over FullDay3DPhysNet v15:
1) Continuous 36h overlapping windows ([-6h .. 00..23 UTC .. +6h]):
   - Eliminates the midnight boundary cut at 21 UTC (our #1 worst hour: V=0.876!) and 03 UTC.
   - Evaluates & backpropagates cleanly on the central 24h slice [6:30] while using +-6h context
     strictly respecting split boundaries (zero leakage via `limite`).
2) Factorized 2D Axial Attention (E-W Row Attention across Callejon de Huaylas <-> Cordillera
   Blanca <-> Conchucos + N-S Column Attention along the Cordillera) at BOTH 36x20 and 18x10,
   plus 36h Temporal Transformers at 9x5 and 3D Conv3d ((3,3,3)+(5,1,1)) at every scale!
3) Fixed WindPriorityPhysicsLoss (75% U,V + 25% auxiliary Td->RH,T thermal regularization +
   clean RMSE-aligned spd_w=0.02, grad_w=0.01 — fixes v15's std_rat=1.00 wind variance inflation!)
   alongside 100% ThermoOnlyPhysicsLoss mode.
"""
import copy
from datetime import datetime, timedelta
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
from train.v4.features_v8 import build_static_features_v8
from train.v4.features_v10 import assemble_features_v10
from train.v4.train_specialists_v15 import ThermoOnlyPhysicsLoss, _COS32, _SIN32
from train.v4.train_st_daynet import FiLMRes2D
from train.v4.train_thermo_dew_v6 import _rh_from_td_t_torch, _td_from_rh_t_torch
from train.v4.trainer_base import SpatialSelfAttention, build_clock_features, make_group_norm


class WindPriorityPhysicsLoss(nn.Module):
    """Clean RMSE-aligned Wind-Priority loss:
    75% gradient focus on rotated (U, V) + 25% auxiliary thermodynamic supervision on (RH, T)
    so the backbone learns thermal slope forcing without inflating wind variance (std_rat ~ 0.90).
    """
    def __init__(self, var_weights=(0.10, 0.15, 0.375, 0.375), spd_w=0.02, grad_w=0.01):
        super().__init__()
        self.register_buffer('s_scale', torch.tensor(S_SCALE, dtype=torch.float32))
        w = torch.tensor(var_weights, dtype=torch.float32)
        self.register_buffer('vw', w / w.sum())
        self.spd_w = float(spd_w)
        self.grad_w = float(grad_w)

    def forward(self, pred_phys, targ_phys, sample_weight=None):
        # pred_phys, targ_phys: (N, H, W, 4)
        err = (pred_phys - targ_phys) / self.s_scale.view(1, 1, 1, 4)
        if sample_weight is not None:
            sw = sample_weight.to(err.dtype).view(-1, 1, 1, 1)
            mse_s = (sw * (err ** 2)).mean(dim=(0, 1, 2)) / sw.mean().clamp_min(1e-6)
        else:
            mse_s = torch.mean(err ** 2, dim=(0, 1, 2))
        rmse_s = torch.sqrt(mse_s + 1e-8)
        base = torch.sum(self.vw * rmse_s)

        loss = base
        if self.spd_w > 0.0:
            p_spd = torch.sqrt(pred_phys[..., 2] ** 2 + pred_phys[..., 3] ** 2 + 1e-6)
            t_spd = torch.sqrt(targ_phys[..., 2] ** 2 + targ_phys[..., 3] ** 2 + 1e-6)
            if sample_weight is not None:
                sw3 = sample_weight.to(err.dtype).view(-1, 1, 1)
                l_spd = torch.sqrt((sw3 * (p_spd - t_spd) ** 2).mean() / sw3.mean().clamp_min(1e-6) + 1e-8) / 2.5
            else:
                l_spd = torch.sqrt(torch.mean((p_spd - t_spd) ** 2) + 1e-8) / 2.5
            loss = loss + self.spd_w * l_spd

        if self.grad_w > 0.0:
            pu, pv = pred_phys[..., 2], pred_phys[..., 3]
            tu, tv = targ_phys[..., 2], targ_phys[..., 3]
            l_grad = 0.25 * (
                torch.sqrt(torch.mean(((pu[:, :, 1:] - pu[:, :, :-1]) - (tu[:, :, 1:] - tu[:, :, :-1])) ** 2) + 1e-8) / S_SCALE[2]
                + torch.sqrt(torch.mean(((pu[:, 1:, :] - pu[:, :-1, :]) - (tu[:, 1:, :] - tu[:, :-1, :])) ** 2) + 1e-8) / S_SCALE[2]
                + torch.sqrt(torch.mean(((pv[:, :, 1:] - pv[:, :, :-1]) - (tv[:, :, 1:] - tv[:, :, :-1])) ** 2) + 1e-8) / S_SCALE[3]
                + torch.sqrt(torch.mean(((pv[:, 1:, :] - pv[:, :-1, :]) - (tv[:, 1:, :] - tv[:, :-1, :])) ** 2) + 1e-8) / S_SCALE[3]
            )
            loss = loss + self.grad_w * l_grad
        return loss


def apply_supreme_v16_output(base_phys, raw, target_mode):
    """Map raw network outputs to physical (..., 70, 35, 4) predictions.
    Supports both frame (B, H, W, C) and sequence (B, T, H, W, C) tensors cleanly.
    """
    if target_mode == 'thermo_only':
        td_base = _td_from_rh_t_torch(base_phys[..., 0], base_phys[..., 1])
        td_pred = td_base + raw[..., 0] * 0.12
        t_pred = base_phys[..., 1] + raw[..., 1]
        rh_pred = torch.clamp(_rh_from_td_t_torch(td_pred, t_pred), 0.0, 100.0)
        return torch.stack([rh_pred, t_pred, base_phys[..., 2], base_phys[..., 3]], dim=-1)
    # 'wind_priority' (or 'all_v16'): [dTd_raw, dT, dU_along32, dU_cross32]
    td_base = _td_from_rh_t_torch(base_phys[..., 0], base_phys[..., 1])
    td_pred = td_base + raw[..., 0] * 0.12
    t_pred = base_phys[..., 1] + raw[..., 1]
    rh_pred = torch.clamp(_rh_from_td_t_torch(td_pred, t_pred), 0.0, 100.0)
    d_along, d_cross = raw[..., 2], raw[..., 3]
    du = -_SIN32 * d_along + _COS32 * d_cross
    dv =  _COS32 * d_along + _SIN32 * d_cross
    return torch.stack([rh_pred, t_pred, base_phys[..., 2] + du, base_phys[..., 3] + dv], dim=-1)


def group_into_36h_window_tensors(xc, xf, sv, base, y, times, pad_h=6):
    """Group timestamps into overlapping T=(24 + 2*pad_h)=36h continuous windows per calendar day.

    Every day d gets timestamps [d 00:00 - pad_h .. d 23:00 + pad_h].
    Indices [pad_h : pad_h + 24] are the exact canonical 24h of day d (`center_valid`).
    Any timestamp absent from `times` (e.g., before dataset start or across split boundary) is
    cleanly clamped for feature stability and marked valid=0 so it never corrupts loss or attention.
    """
    T = 24 + 2 * pad_h
    times_str = [str(t) for t in times]
    pos = {t: i for i, t in enumerate(times_str)}
    day_keys = sorted(set(t[:8] for t in times_str))
    D = len(day_keys)

    xc_d = np.zeros((D, T) + xc.shape[1:], dtype=np.float32)
    xf_d = np.zeros((D, T) + xf.shape[1:], dtype=np.float32)
    sv_d = np.zeros((D, T) + sv.shape[1:], dtype=np.float32)
    b_d  = np.zeros((D, T) + base.shape[1:], dtype=np.float32)
    y_d  = np.zeros((D, T) + y.shape[1:], dtype=np.float32) if y is not None else None
    h_d  = np.zeros((D, T), dtype=np.int64)
    l_d  = np.zeros((D, T), dtype=np.float32)
    val_d = np.zeros((D, T), dtype=np.float32)
    cen_d = np.zeros((D, T), dtype=np.float32)

    rev_map = [None] * len(times_str)
    for di, dk in enumerate(day_keys):
        dt0 = datetime.strptime(dk + '00', '%Y%m%d%H')
        # Find nearest valid fallback inside this day for any missing boundary pad hour
        day_indices = [pos[dk + f'{hh:02d}'] for hh in range(24) if (dk + f'{hh:02d}') in pos]
        fallback_first = day_indices[0]
        fallback_last = day_indices[-1]
        for ti_pos in range(T):
            rel_h = ti_pos - pad_h  # -6 .. +29
            dt = dt0 + timedelta(hours=rel_h)
            key = dt.strftime('%Y%m%d%H')
            h_val = dt.hour
            h_d[di, ti_pos] = h_val
            l_d[di, ti_pos] = float(h_val)
            if key in pos:
                idx = pos[key]
                xc_d[di, ti_pos] = xc[idx]
                xf_d[di, ti_pos] = xf[idx]
                sv_d[di, ti_pos] = sv[idx]
                b_d[di, ti_pos] = base[idx]
                if y_d is not None:
                    y_d[di, ti_pos] = y[idx]
                val_d[di, ti_pos] = 1.0
                if 0 <= rel_h < 24:
                    cen_d[di, ti_pos] = 1.0
                    rev_map[idx] = (di, ti_pos)
            else:
                fb = fallback_first if rel_h < 0 else fallback_last
                xc_d[di, ti_pos] = xc[fb]
                xf_d[di, ti_pos] = xf[fb]
                sv_d[di, ti_pos] = sv[fb]
                b_d[di, ti_pos] = base[fb]
                if y_d is not None:
                    y_d[di, ti_pos] = y[fb]
                val_d[di, ti_pos] = 0.0

    return {
        'xc': xc_d, 'xf': xf_d, 'sv': sv_d, 'base': b_d, 'y': y_d,
        'h': h_d, 'l': l_d, 'valid': val_d, 'center': cen_d, 'rev_map': rev_map,
    }


class FactorizedAxialAttention2D(nn.Module):
    """Factorized 2D Axial Attention: E-W Row Attention (valley-ridge-valley) + N-S Col Attention (along Cordillera)."""
    def __init__(self, dim, height, width, heads=4):
        super().__init__()
        self.row_pos = nn.Parameter(torch.zeros(1, width, dim))
        self.col_pos = nn.Parameter(torch.zeros(1, height, dim))
        nn.init.trunc_normal_(self.row_pos, std=0.02)
        nn.init.trunc_normal_(self.col_pos, std=0.02)

        self.norm_r = nn.LayerNorm(dim)
        self.attn_r = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_c = nn.LayerNorm(dim)
        self.attn_c = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.gamma_r = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))
        self.gamma_c = nn.Parameter(torch.full((1, dim, 1, 1), 0.1))

    def forward(self, x):
        # x: (N, C, H, W)
        N, C, H, W = x.shape
        # 1) E-W Row attention across W for each row
        xr = x.permute(0, 2, 3, 1).reshape(N * H, W, C) + self.row_pos[:, :W, :]
        xrn = self.norm_r(xr)
        ar, _ = self.attn_r(xrn, xrn, xrn, need_weights=False)
        x = x + self.gamma_r * ar.reshape(N, H, W, C).permute(0, 3, 1, 2)

        # 2) N-S Col attention along H for each column
        xc = x.permute(0, 3, 2, 1).reshape(N * W, H, C) + self.col_pos[:, :H, :]
        xcn = self.norm_c(xc)
        ac, _ = self.attn_c(xcn, xcn, xcn, need_weights=False)
        x = x + self.gamma_c * ac.reshape(N, W, H, C).permute(0, 3, 2, 1)
        return x


class Gated3DConvBlock(nn.Module):
    """True 3D Spatiotemporal Conv3d ((3,3,3) + (5,1,1)) over all T=36h, gated at 00 UTC boundaries."""
    def __init__(self, ch, drop=0.06):
        super().__init__()
        self.norm = make_group_norm(ch)
        self.dw3d = nn.Conv3d(ch, ch, kernel_size=(3, 3, 3), padding=(1, 1, 1), groups=ch, bias=False)
        self.dwt5 = nn.Conv3d(ch, ch, kernel_size=(5, 1, 1), padding=(2, 0, 0), groups=ch, bias=False)
        self.pw = nn.Conv3d(ch, ch, kernel_size=1)
        self.drop = nn.Dropout3d(drop) if drop > 0 else nn.Identity()
        self.gamma = nn.Parameter(1e-2 * torch.ones(1, 1, ch, 1, 1))

    def forward(self, x_bt, is_00_bt):
        # x_bt: (B, T, C, H, W), is_00_bt: (B, T) float in {0, 1}
        B, T, C, H, W = x_bt.shape
        x_n = self.norm(x_bt.reshape(-1, C, H, W)).reshape(B, T, C, H, W)
        # Attenuate 00 UTC contributions into temporal kernel so WRF reset never bleeds into 01-23 UTC
        non00 = (1.0 - is_00_bt).view(B, T, 1, 1, 1)
        vol = (x_n * non00).permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)
        h = self.pw(F.gelu(self.dw3d(vol) + self.dwt5(vol)))
        h = self.drop(h).permute(0, 2, 1, 3, 4)
        return x_bt + self.gamma * (h * non00)


class TemporalTransformerBlock36(nn.Module):
    """Temporal self-attention + depthwise 1D temporal conv supporting continuous 36h+ windows."""
    def __init__(self, dim, heads=4, max_t=48):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, max_t, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.tconv = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x_bt, valid_mask):
        B, T, C, H, W = x_bt.shape
        seq = x_bt.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C) + self.pos[:, :T, :]
        kpm = (~valid_mask).unsqueeze(1).expand(B, H * W, T).reshape(B * H * W, T)
        kpm = kpm & (~kpm.all(dim=1, keepdim=True))
        sn = self.norm1(seq)
        aout, _ = self.attn(sn, sn, sn, key_padding_mask=kpm, need_weights=False)
        conv_term = self.tconv(sn.transpose(1, 2)).transpose(1, 2)
        seq = seq + aout + 0.5 * conv_term
        seq = seq + self.mlp(self.norm2(seq))
        return seq.reshape(B, H, W, T, C).permute(0, 3, 4, 1, 2)


class SupremeAxial3DNet(nn.Module):
    """Continuous 36h Factorized Axial-Attention + 3D Conv Spatiotemporal U-Net (ZERO syn_vec!)."""
    def __init__(self, cfg, grid, static_norm):
        super().__init__()
        w = int(cfg.get('width', 40))
        cw = int(cfg.get('coarse_w', 52))
        sm_ch = int(cfg.get('static_map_ch', 10))
        dp = float(cfg.get('drop_path', 0.08))
        self.target_mode = str(cfg.get('target_mode', 'wind_priority'))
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

        # Scale 1 (72x40): 2D + 3D Conv
        self.e1 = FiLMRes2D(w1, w1, cond_dim, drop_path=0.0)
        self.e1_3d = Gated3DConvBlock(w1, drop=0.05)

        # Scale 2 (36x20): 2D + Factorized E-W / N-S Axial Attention + 3D Conv
        self.e2 = FiLMRes2D(w1, w2, cond_dim, drop_path=dp * 0.4)
        self.e2_ax = FactorizedAxialAttention2D(w2, 36, 20, heads=4)
        self.e2_3d = Gated3DConvBlock(w2, drop=0.06)

        # Scale 3 (18x10): 2D + Factorized E-W / N-S Axial Attention + 3D Conv
        self.e3 = FiLMRes2D(w2, w3, cond_dim, drop_path=dp * 0.7)
        self.e3_ax = FactorizedAxialAttention2D(w3, 18, 10, heads=4)
        self.e3_3d = Gated3DConvBlock(w3, drop=0.08)

        # Bottleneck (9x5): 2x 36h Temporal Transformer + Global Spatial Attention
        self.bot1 = FiLMRes2D(w3, w4, cond_dim, drop_path=dp)
        self.t_blk1 = TemporalTransformerBlock36(w4, heads=4, max_t=48)
        self.s_bot = SpatialSelfAttention(w4, 9, 5, heads=4)
        self.t_blk2 = TemporalTransformerBlock36(w4, heads=4, max_t=48)
        self.bot2 = FiLMRes2D(w4, w4, cond_dim, drop_path=dp)

        # Decoder with Axial + 3D refinement
        self.u3 = FiLMRes2D(w4 + w3, w3, cond_dim, drop_path=dp * 0.5)
        self.u3_ax = FactorizedAxialAttention2D(w3, 18, 10, heads=4)
        self.u2 = FiLMRes2D(w3 + w2, w2, cond_dim, drop_path=dp * 0.25)
        self.u2_3d = Gated3DConvBlock(w2, drop=0.06)
        self.u1 = FiLMRes2D(w2 + w1, w1, cond_dim, drop_path=0.0)
        self.u1_3d = Gated3DConvBlock(w1, drop=0.05)

        out_ch = 2 if self.target_mode == 'thermo_only' else 4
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
        is00_bt = (h_utc == 0).float()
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
        x = F.pad(x, (2, 3, 1, 1), mode='replicate')  # 72x40

        e1 = self.e1(self.f_stem(x), cond)
        e1 = self.e1_3d(e1.reshape(B, T, *e1.shape[1:]), is00_bt).reshape(BT, *e1.shape[1:])

        e2 = self.e2_ax(self.e2(F.avg_pool2d(e1, 2), cond))
        e2 = self.e2_3d(e2.reshape(B, T, *e2.shape[1:]), is00_bt).reshape(BT, *e2.shape[1:])

        e3 = self.e3_ax(self.e3(F.avg_pool2d(e2, 2), cond))
        e3 = self.e3_3d(e3.reshape(B, T, *e3.shape[1:]), is00_bt).reshape(BT, *e3.shape[1:])

        vm_bool = (valid_mask > 0.5) if valid_mask.dtype != torch.bool else valid_mask
        b = self.bot1(F.avg_pool2d(e3, 2), cond)
        b = self.t_blk1(b.reshape(B, T, *b.shape[1:]), vm_bool)
        b = self.s_bot(b.reshape(BT, *b.shape[2:]))
        b = self.t_blk2(b.reshape(B, T, *b.shape[1:]), vm_bool).reshape(BT, *b.shape[1:])
        b = self.bot2(b, cond)

        d3 = self.u3_ax(self.u3(torch.cat([F.interpolate(b, size=e3.shape[2:], mode='bilinear', align_corners=False), e3], dim=1), cond))
        d2 = self.u2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1), cond)
        d2 = self.u2_3d(d2.reshape(B, T, *d2.shape[1:]), is00_bt).reshape(BT, *d2.shape[1:])
        d1 = self.u1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1), cond)
        d1 = self.u1_3d(d1.reshape(B, T, *d1.shape[1:]), is00_bt).reshape(BT, *d1.shape[1:])
        d1 = d1[:, :, 1:71, 2:37]  # crop back to exact 70x35

        r_rest = self.head_rest(d1)
        if self.dual_head:
            is00 = (h_utc.reshape(BT) == 0).float().view(-1, 1, 1, 1)
            r = is00 * self.head_00(d1) + (1.0 - is00) * r_rest
        else:
            r = r_rest

        out_ch = r.shape[1]
        r = r.reshape(B, T, out_ch, 70, 35).permute(0, 1, 3, 4, 2)
        if self.target_mode == 'thermo_only':
            return r * self.s_scale[..., 0:2]
        return r * self.s_scale


def build_supreme_axial3d_net(cfg, grid, static_norm):
    return SupremeAxial3DNet(cfg, grid, static_norm)


def train_supreme_axial3d(
    target_mode='wind_priority',  # 'wind_priority' or 'thermo_only'
    split='dev',
    seed=0,
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    feat_version='v10',
    pad_h=6,
    width=40,
    coarse_w=52,
    epochs=58,
    batch_days=1,
    lr=7.5e-4,
    wd=8e-2,
    noise_std=0.09,
    ema_decay=0.992,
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
    tr_mask, va_mask, limite = get_split_masks(ts_tr, split)

    feats = assemble_features_v10(
        X_tr, ts_tr, sfeat, st,
        offsets=offsets, limite=limite, causal_mode=False, compact_feats=True,
    )
    c_mu, c_sd = compute_channel_stats(feats['coarse'][tr_mask])
    f_mu, f_sd = compute_channel_stats(feats['fine_dyn'][tr_mask])
    s_mu = feats['syn_vec'][tr_mask].mean(axis=0, keepdims=True).astype(np.float32)
    s_sd = (feats['syn_vec'][tr_mask].std(axis=0, keepdims=True) + 1e-6).astype(np.float32)

    xc_all = ((feats['coarse'] - c_mu) / c_sd).astype(np.float32)
    xf_all = ((feats['fine_dyn'] - f_mu) / f_sd).astype(np.float32)
    sv_all = ((feats['syn_vec'] - s_mu) / s_sd).astype(np.float32)
    base_all = feats['Xi']

    # Strictly separate train vs val before building 36h windows -> ZERO temporal leakage across split!
    d_tr = group_into_36h_window_tensors(
        xc_all[tr_mask], xf_all[tr_mask], sv_all[tr_mask], base_all[tr_mask], Y_tr[tr_mask], ts_tr[tr_mask], pad_h=pad_h
    )
    d_va = None
    if va_mask.any():
        d_va = group_into_36h_window_tensors(
            xc_all[va_mask], xf_all[va_mask], sv_all[va_mask], base_all[va_mask], Y_tr[va_mask], ts_tr[va_mask], pad_h=pad_h
        )

    lo_clip = Y_tr[tr_mask].min(axis=(0, 1, 2)).astype(np.float32)
    hi_clip = Y_tr[tr_mask].max(axis=(0, 1, 2)).astype(np.float32)
    lo_clip[0], hi_clip[0] = 0.0, 100.0

    mcfg = dict(
        c_coarse=int(xc_all.shape[1]),
        c_fine=int(xf_all.shape[1]),
        c_static=int(sfeat['norm'].shape[0]),
        syn_dim=int(sv_all.shape[1]),
        offsets=list(offsets),
        causal_mode=False,
        base_mode='xi',
        compact_feats=True,
        feat_version=feat_version,
        target_mode=target_mode,
        pad_h=int(pad_h),
        width=width,
        coarse_w=coarse_w,
        static_map_ch=10,
        drop_path=0.08,
        dual_head=True,
    )

    model = SupremeAxial3DNet(mcfg, sfeat['grid'], sfeat['norm']).to(device)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_days = len(d_tr['xc'])
    steps_per_ep = math.ceil(n_days / batch_days)
    total_steps = epochs * steps_per_ep
    warmup = max(2 * steps_per_ep, 10)

    def lr_lambda(st_i):
        if st_i < warmup:
            return float(st_i + 1) / float(warmup)
        prog = float(st_i - warmup) / float(max(total_steps - warmup, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler('cuda', init_scale=2**12, enabled=(device == 'cuda'))

    wp_loss = WindPriorityPhysicsLoss(var_weights=(0.10, 0.15, 0.375, 0.375), spd_w=0.02, grad_w=0.01).to(device)
    th_loss = ThermoOnlyPhysicsLoss(grad_t_w=0.03).to(device)
    s_t = torch.tensor(S_SCALE, dtype=torch.float32, device=device)

    ema_p = list(ema.parameters())
    mod_p = list(model.parameters())

    tag = name or f'supreme_axial3d_{target_mode}_v16'
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n_days)
        ep_l, nb = 0.0, 0
        for i in range(0, n_days, batch_days):
            idx = perm[i:i + batch_days]
            xc = torch.from_numpy(d_tr['xc'][idx]).to(device)
            xf = torch.from_numpy(d_tr['xf'][idx]).to(device)
            sv = torch.from_numpy(d_tr['sv'][idx]).to(device)
            hh = torch.from_numpy(d_tr['h'][idx]).to(device)
            ll = torch.from_numpy(d_tr['l'][idx]).to(device)
            vm = torch.from_numpy(d_tr['valid'][idx]).to(device)
            cm = torch.from_numpy(d_tr['center'][idx]).to(device)
            bb = torch.from_numpy(d_tr['base'][idx]).to(device)
            yy = torch.from_numpy(d_tr['y'][idx]).to(device)

            if noise_std > 0:
                xc = xc + noise_std * torch.randn_like(xc)
                xf = xf + noise_std * torch.randn_like(xf)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                raw = model(xc, xf, sv, hh, ll, vm).float()
                pred = apply_supreme_v16_output(bb, raw, target_mode)
                # Supervise ONLY central 24h slice [pad_h : pad_h+24] so every hour gets equal weight
                cm_bool = cm > 0.5
                pv = pred[cm_bool]
                yv = yy[cm_bool]
                if target_mode == 'thermo_only':
                    loss = th_loss(pv[..., 0:2], yv[..., 0:2])
                else:
                    loss = wp_loss(pv, yv)
                # 1h temporal difference consistency inside central 01..23 UTC
                c_sl = slice(pad_h + 1, pad_h + 24)
                p_c, y_c, m_c = pred[:, c_sl], yy[:, c_sl], cm[:, c_sl]
                m1 = (m_c[:, 1:] > 0.5) & (m_c[:, :-1] > 0.5)
                if m1.any():
                    dp1 = (p_c[:, 1:] - p_c[:, :-1])[m1]
                    dy1 = (y_c[:, 1:] - y_c[:, :-1])[m1]
                    if target_mode == 'thermo_only':
                        loss = loss + 0.05 * 0.5 * torch.sum(torch.sqrt(torch.mean((dp1[..., 0:2] - dy1[..., 0:2]) ** 2, dim=(0, 1, 2)) + 1e-8) / s_t[0:2])
                    else:
                        loss = loss + 0.06 * 0.5 * torch.sum(torch.sqrt(torch.mean((dp1[..., 2:4] - dy1[..., 2:4]) ** 2, dim=(0, 1, 2)) + 1e-8) / s_t[2:4])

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
            ep_l += float(loss.detach())
            nb += 1

        if ep in (0, 19, 39, epochs - 1):
            print(f'[{tag} {split} s{seed}] ep {ep+1}/{epochs} loss={ep_l/max(nb,1):.4f} ({time.time()-t0:.1f}s)', flush=True)

    # Validation OOF
    if d_va is not None:
        ema.eval()
        out_days = []
        with torch.inference_mode():
            for i in range(0, len(d_va['xc']), 1):
                with torch.amp.autocast('cuda', enabled=False):
                    r = ema(
                        torch.from_numpy(d_va['xc'][i:i + 1]).to(device),
                        torch.from_numpy(d_va['xf'][i:i + 1]).to(device),
                        torch.from_numpy(d_va['sv'][i:i + 1]).to(device),
                        torch.from_numpy(d_va['h'][i:i + 1]).to(device),
                        torch.from_numpy(d_va['l'][i:i + 1]).to(device),
                        torch.from_numpy(d_va['valid'][i:i + 1]).to(device),
                    ).float()
                    bb = torch.from_numpy(d_va['base'][i:i + 1]).to(device)
                    p = apply_supreme_v16_output(bb, r, target_mode).cpu().numpy()
                out_days.append(p)
        pred_days = np.concatenate(out_days, axis=0)
        pred_va = np.stack([pred_days[di, tp] for di, tp in d_va['rev_map']], axis=0).astype(np.float32)
        pred_va = np.clip(pred_va, lo_clip, hi_clip)
        res = evaluate_predictions(pred_va, Y_tr[va_mask], ts_tr[va_mask], label=f'{tag}_{split}_s{seed}')
        print('  ' + format_eval(res), flush=True)
        if save_oof:
            oof_dir = os.path.join(AQUI, 'oof')
            os.makedirs(oof_dir, exist_ok=True)
            np.save(os.path.join(oof_dir, f'{tag}_{split}_s{seed}.npy'), pred_va)

    if save_ckpt:
        m_dir = os.path.join(RAIZ, 'models', 'v4')
        os.makedirs(m_dir, exist_ok=True)
        ckpt_path = os.path.join(m_dir, f'{tag}_{split}_s{seed}.pt')
        torch.save({
            'arch': 'SupremeAxial3DNet',
            'cfg': mcfg,
            'norm': {'c_mu': c_mu, 'c_sd': c_sd, 'f_mu': f_mu, 'f_sd': f_sd, 's_mu': s_mu, 's_sd': s_sd},
            'lo_clip': lo_clip,
            'hi_clip': hi_clip,
            'state_dict': {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in ema.state_dict().items()},
        }, ckpt_path)
        print(f'Saved checkpoint {ckpt_path}', flush=True)
