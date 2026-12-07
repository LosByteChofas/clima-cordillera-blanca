"""Phase 3A: WindFlowNet v6 — Dynamics-focused architecture & vector-physics loss for U, V (64% of error).

Architecture:
- Coarse 17x13 encoder with dilated convs + SpatialSelfAttention -> grid_sample to 70x35.
- Fine 70x35 multi-scale dilated residual blocks (d=1,2,4) + ConvNeXt 7x7 blocks + SpatialSelfAttention at 35x17.
- Separate Thermodynamics (RH, T) and Wind (U, V) decoder heads.

Physics-informed Wind Loss (`WindPhysicsLoss`):
- Base KaggleMetricLoss (with optional higher weight on U, V or balanced).
- Vector wind speed RMSE: ||(U, V)||_2.
- Spatial divergence (dU/dx + dV/dy) and vorticity (dV/dx - dU/dy) matching to preserve valley channeling.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.v4.common import S_SCALE
from train.v4.trainer_base import DropPath, SpatialSelfAttention, build_clock_features, make_group_norm


class _ResBlock(nn.Module):
    def __init__(self, c, dilation=1, drop_path=0.0, drop2d=0.1):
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


class _ConvNeXtBlock(nn.Module):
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
        h = self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))
        return x + self.dp(self.gamma * h)


class WindFlowNet(nn.Module):
    """Dual-scale physics-aware architecture specialized for Andean wind channeling and thermal flows."""
    def __init__(self, cfg, grid, static_norm):
        super().__init__()
        w = int(cfg.get('width', 40))
        cw = int(cfg.get('coarse_w', 48))
        sm_ch = int(cfg.get('static_map_ch', 8))
        dp = float(cfg.get('drop_path', 0.08))
        d2 = float(cfg.get('drop2d', 0.12))

        self.register_buffer('grid', torch.as_tensor(grid, dtype=torch.float32))
        self.register_buffer('static_norm', torch.as_tensor(static_norm, dtype=torch.float32).unsqueeze(0))
        self.register_buffer('out_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 4, 1, 1))

        self.spatial_map = nn.Parameter(torch.zeros(1, sm_ch, 70, 35))
        nn.init.trunc_normal_(self.spatial_map, std=0.02)

        # Coarse 17x13 encoder + global attention
        self.c_stem = nn.Sequential(
            nn.Conv2d(cfg['c_coarse'], cw, 3, padding=1, bias=False),
            make_group_norm(cw),
            nn.GELU(),
        )
        self.c_blk = nn.Sequential(
            _ResBlock(cw, dilation=1, drop_path=dp * 0.5, drop2d=d2 * 0.5),
            _ResBlock(cw, dilation=2, drop_path=dp * 0.5, drop2d=d2 * 0.5),
        )
        self.c_attn = SpatialSelfAttention(cw, 17, 13, heads=4)

        # Fine 70x35 stem
        in_fine = cfg['c_fine'] + cfg['c_static'] + cw + sm_ch
        self.f_stem = nn.Sequential(
            nn.Conv2d(in_fine, w, 3, padding=1, bias=False),
            make_group_norm(w),
            nn.GELU(),
        )
        self.film_net = nn.Sequential(
            nn.Linear(32, w * 2),
            nn.GELU(),
            nn.Linear(w * 2, w * 2),
        )

        # Full-res dilated + ConvNeXt backbone
        self.f_b1 = _ResBlock(w, dilation=1, drop_path=dp * 0.5, drop2d=d2 * 0.5)
        self.f_b2 = _ResBlock(w, dilation=2, drop_path=dp * 0.7, drop2d=d2 * 0.7)
        self.f_cnx1 = _ConvNeXtBlock(w, k=7, drop_path=dp)

        # Mid-scale pooled branch (35x17) with global spatial attention
        self.down = nn.AvgPool2d(2)
        self.mid_conv = _ResBlock(w, dilation=1, drop_path=dp, drop2d=d2)
        self.mid_attn = SpatialSelfAttention(w, 35, 17, heads=4)

        # Refinement after skip fusion
        self.fuse = nn.Sequential(
            nn.Conv2d(w * 2, w, 1, bias=False),
            make_group_norm(w),
            nn.GELU(),
        )
        self.f_b3 = _ResBlock(w, dilation=4, drop_path=dp, drop2d=d2)
        self.f_cnx2 = _ConvNeXtBlock(w, k=5, drop_path=dp)

        # Split heads: thermo (RH, T) and wind (U, V) with dual 00/rest UTC
        def _make_head(out_c):
            return nn.Sequential(
                nn.Conv2d(w, w, 3, padding=1, bias=False),
                make_group_norm(w),
                nn.GELU(),
                nn.Conv2d(w, out_c, 1),
            )

        self.head_th_00 = _make_head(2)
        self.head_th_rest = _make_head(2)
        self.head_uv_00 = _make_head(2)
        self.head_uv_rest = _make_head(2)
        for h in (self.head_th_00, self.head_th_rest, self.head_uv_00, self.head_uv_rest):
            nn.init.zeros_(h[-1].weight)
            nn.init.zeros_(h[-1].bias)

    def forward(self, x_coarse, x_fine, syn_vec, hours_utc, lead_00):
        B = x_coarse.shape[0]
        hc = self.c_attn(self.c_blk(self.c_stem(x_coarse)))
        grid = self.grid.expand(B, -1, -1, -1)
        hc_up = F.grid_sample(hc, grid, mode='bilinear', padding_mode='border', align_corners=True)

        st_exp = self.static_norm.expand(B, -1, -1, -1)
        sm_exp = self.spatial_map.expand(B, -1, -1, -1)
        h = self.f_stem(torch.cat([x_fine, st_exp, hc_up, sm_exp], dim=1))

        clk = build_clock_features(hours_utc, lead_00)
        gb = self.film_net(clk).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        h = h * (1.0 + gamma) + beta

        h1 = self.f_cnx1(self.f_b2(self.f_b1(h)))
        m = self.mid_attn(self.mid_conv(self.down(h1)))
        m_up = F.interpolate(m, size=(70, 35), mode='bilinear', align_corners=True)
        h2 = self.f_cnx2(self.f_b3(self.fuse(torch.cat([h1, m_up], dim=1))))

        is00 = (hours_utc == 0).float().view(B, 1, 1, 1)
        th = is00 * self.head_th_00(h2) + (1.0 - is00) * self.head_th_rest(h2)
        uv = is00 * self.head_uv_00(h2) + (1.0 - is00) * self.head_uv_rest(h2)
        out = torch.cat([th, uv], dim=1) * self.out_scale
        return out.permute(0, 2, 3, 1).contiguous()


def build_wind_flow_net(cfg, grid, static_norm):
    return WindFlowNet(cfg, grid, static_norm)


class WindPhysicsLoss(nn.Module):
    """KaggleMetricLoss + wind speed & spatial divergence/vorticity gradient matching."""
    def __init__(self, var_weights=(0.18, 0.20, 0.31, 0.31), grad_w=0.05, spd_w=0.05, eps=1e-6):
        super().__init__()
        self.register_buffer('scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 4))
        vw = torch.tensor(var_weights, dtype=torch.float32)
        self.register_buffer('vw', vw / vw.sum())
        self.grad_w = float(grad_w)
        self.spd_w = float(spd_w)
        self.eps = float(eps)

    def forward(self, pred_phys, target_phys, hours_utc=None, sample_weight=None):
        err = (pred_phys - target_phys) / self.scale
        w = torch.ones((err.shape[0], 1, 1, 1), dtype=err.dtype, device=err.device)
        if sample_weight is not None:
            w = w * sample_weight.to(err.dtype).view(-1, 1, 1, 1)
        w_mean = w.mean().clamp_min(1e-6)
        mse_s = (w * (err ** 2)).mean(dim=(0, 1, 2)) / w_mean
        rmse_s = torch.sqrt(mse_s + self.eps)
        loss = (self.vw * rmse_s).sum() * 1.0

        # Wind speed magnitude matching (U, V)
        if self.spd_w > 0.0:
            spd_p = torch.sqrt(pred_phys[..., 2] ** 2 + pred_phys[..., 3] ** 2 + 1e-4)
            spd_t = torch.sqrt(target_phys[..., 2] ** 2 + target_phys[..., 3] ** 2 + 1e-4)
            spd_rmse = torch.sqrt((w[..., 0] * ((spd_p - spd_t) / 2.4) ** 2).mean() / w_mean + self.eps)
            loss = loss + self.spd_w * spd_rmse

        # Spatial gradient matching on U, V (captures divergence/vorticity & channeling)
        if self.grad_w > 0.0:
            uv_p = pred_phys[..., 2:4] / self.scale[..., 2:4]
            uv_t = target_phys[..., 2:4] / self.scale[..., 2:4]
            dx_p = uv_p[:, :, 1:, :] - uv_p[:, :, :-1, :]
            dx_t = uv_t[:, :, 1:, :] - uv_t[:, :, :-1, :]
            dy_p = uv_p[:, 1:, :, :] - uv_p[:, :-1, :, :]
            dy_t = uv_t[:, 1:, :, :] - uv_t[:, :-1, :, :]
            g_loss = torch.sqrt(((dx_p - dx_t) ** 2).mean() + self.eps) + torch.sqrt(((dy_p - dy_t) ** 2).mean() + self.eps)
            loss = loss + self.grad_w * 0.5 * g_loss

        return loss
