"""Phase v16 Orthogonal Specialist Architectures on features_v10 (ZERO syn_vec in FiLM!).

Upgrades our 3 highest-weight orthogonal non-ResUNet architectures to v10 physics +
Td->RH Magnus-Tetens + 32-deg Cordillera Blanca rotated U,V + clean WindPriority / ThermoOnly losses:
1) SpectralUNOSpecialistV16  : 4-scale 2D Fourier Neural Operator (uno_v6/v8 holds 30% RH / 19% T in stacker!)
2) ConvNeXtV2SpecialistV16   : Pure 7x7 depthwise ConvNeXtV2 + Global Response Norm (convnext holds 23% U / 23% V!)
3) TopoMeshGNNV16            : Multi-scale directed terrain-advection Graph Net r=1,2,4,8 (topomesh holds 6-9%!)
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
from train.v4.train_convnext_unet import LayerNorm2d
from train.v4.train_specialists_v15 import ThermoOnlyPhysicsLoss
from train.v4.train_spectral_uno import FiLMUNOBlock
from train.v4.train_supreme_axial3d_v16 import WindPriorityPhysicsLoss, apply_supreme_v16_output
from train.v4.train_topomesh_gnn import EdgeConditionedMPBlock, MESH_OFFSETS, _build_static_edge_tensors, _shift_2d
from train.v4.trainer_base import (
    DropPath,
    SpatialSelfAttention,
    build_clock_features,
    make_group_norm,
    prepare_frame_split_data,
)


# ---------------------------------------------------------------------------
# 1) SpectralUNOSpecialistV16 (Fourier Neural Operator on features_v10)
# ---------------------------------------------------------------------------
class SpectralUNOSpecialistV16(nn.Module):
    def __init__(self, cfg, grid, static_norm):
        super().__init__()
        w = int(cfg.get('width', 40))
        cw = int(cfg.get('coarse_w', 52))
        sm_ch = int(cfg.get('static_map_ch', 10))
        dp = float(cfg.get('drop_path', 0.08))
        d2 = float(cfg.get('drop2d', 0.14))
        self.target_mode = str(cfg.get('target_mode', 'wind_priority'))

        self.register_buffer('grid', torch.as_tensor(grid, dtype=torch.float32))
        self.register_buffer('static_norm', torch.as_tensor(static_norm, dtype=torch.float32).unsqueeze(0))
        self.register_buffer('s_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 4))

        cond_dim = 64
        self.cond_mlp = nn.Sequential(nn.Linear(32, cond_dim), nn.GELU(), nn.Linear(cond_dim, cond_dim), nn.GELU())

        self.c_stem = nn.Sequential(nn.Conv2d(cfg['c_coarse'], cw, 3, padding=1), make_group_norm(cw), nn.GELU())
        self.c_uno1 = FiLMUNOBlock(cw, cw, cond_dim, modes1=5, modes2=4)
        self.c_uno2 = FiLMUNOBlock(cw, cw, cond_dim, modes1=5, modes2=4)
        self.spatial_map = nn.Parameter(torch.zeros(1, sm_ch, 70, 35))
        nn.init.trunc_normal_(self.spatial_map, std=0.02)

        in_fine = cw + cfg['c_fine'] + cfg['c_static'] + sm_ch
        w1 = w
        w2 = ((int(w * 1.5) + 7) // 8) * 8
        w3 = w * 2
        w4 = w * 2

        self.drop2d = nn.Dropout2d(d2)
        self.e1 = FiLMUNOBlock(in_fine, w1, cond_dim, modes1=10, modes2=6, drop_path=0.0)
        self.e2 = FiLMUNOBlock(w1, w2, cond_dim, modes1=8, modes2=5, drop_path=dp * 0.5)
        self.e3 = FiLMUNOBlock(w2, w3, cond_dim, modes1=6, modes2=4, drop_path=dp * 0.8)
        self.bot = FiLMUNOBlock(w3, w4, cond_dim, modes1=4, modes2=3, drop_path=dp)

        self.u3 = FiLMUNOBlock(w4 + w3, w3, cond_dim, modes1=6, modes2=4, drop_path=dp * 0.5)
        self.u2 = FiLMUNOBlock(w3 + w2, w2, cond_dim, modes1=8, modes2=5, drop_path=dp * 0.25)
        self.u1 = FiLMUNOBlock(w2 + w1, w1, cond_dim, modes1=10, modes2=6, drop_path=0.0)
        self.ref = nn.Sequential(nn.Conv2d(w1, w1, 3, padding=1), make_group_norm(w1), nn.GELU())

        out_ch = 2 if self.target_mode == 'thermo_only' else 4
        self.head_rest = nn.Conv2d(w1, out_ch, 1)
        self.head_00 = nn.Conv2d(w1, out_ch, 1)
        nn.init.zeros_(self.head_rest.weight); nn.init.zeros_(self.head_rest.bias)
        nn.init.zeros_(self.head_00.weight); nn.init.zeros_(self.head_00.bias)

    def forward(self, x_coarse, x_fine, syn_vec, hours_utc, lead_00):
        B = x_coarse.shape[0]
        cond = self.cond_mlp(build_clock_features(hours_utc, lead_00))
        c = self.c_uno2(self.c_uno1(self.c_stem(x_coarse), cond), cond)
        c_up = F.grid_sample(c, self.grid.expand(B, -1, -1, -1), mode='bilinear', align_corners=True)
        x = torch.cat([c_up, x_fine, self.static_norm.expand(B, -1, -1, -1), self.spatial_map.expand(B, -1, -1, -1)], dim=1)
        x = F.pad(x, (2, 3, 1, 1), mode='replicate')  # 72x40

        e1 = self.e1(x, cond)
        e2 = self.e2(F.avg_pool2d(self.drop2d(e1), 2), cond)
        e3 = self.e3(F.avg_pool2d(self.drop2d(e2), 2), cond)
        b = self.bot(F.avg_pool2d(e3, 2), cond)

        d3 = self.u3(torch.cat([F.interpolate(b, size=e3.shape[2:], mode='bilinear', align_corners=False), e3], dim=1), cond)
        d2 = self.u2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1), cond)
        d1 = self.u1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1), cond)
        d1 = self.ref(d1[:, :, 1:71, 2:37])

        is00 = (hours_utc == 0).float().view(-1, 1, 1, 1)
        r = (is00 * self.head_00(d1) + (1.0 - is00) * self.head_rest(d1)).permute(0, 2, 3, 1)
        return r * (self.s_scale[..., 0:2] if self.target_mode == 'thermo_only' else self.s_scale)


# ---------------------------------------------------------------------------
# 2) ConvNeXtV2SpecialistV16 (7x7 depthwise + Global Response Norm on v10)
# ---------------------------------------------------------------------------
class GRN2d(nn.Module):
    """Global Response Normalization (ConvNeXtV2) enhancing inter-channel feature competition."""
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        gx = torch.norm(x.float(), p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        return (self.gamma * (x.float() * nx) + self.beta + x.float()).to(x.dtype)


class FiLMConvNeXtV2Block(nn.Module):
    def __init__(self, dim, cond_dim, kernel_size=7, expansion=3, drop_path=0.0):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = LayerNorm2d(dim)
        hidden = dim * expansion
        self.pw1 = nn.Conv2d(dim, hidden, 1)
        self.grn = GRN2d(hidden)
        self.pw2 = nn.Conv2d(hidden, dim, 1)
        self.film = nn.Linear(cond_dim, 2 * dim)
        self.gamma_ls = nn.Parameter(torch.full((1, dim, 1, 1), 1e-2))
        self.dp = DropPath(drop_path)

    def forward(self, x, cond):
        h = self.norm(self.dwconv(x))
        g, b = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + g.unsqueeze(-1).unsqueeze(-1)) + b.unsqueeze(-1).unsqueeze(-1)
        h = self.pw2(self.grn(F.gelu(self.pw1(h))))
        return x + self.dp(self.gamma_ls * h)


class ConvNeXtV2Stage(nn.Module):
    def __init__(self, cin, cout, cond_dim, depth=2, kernel_size=7, drop_path=0.0):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(cin, cout, 1), LayerNorm2d(cout)) if cin != cout else nn.Identity()
        self.blocks = nn.ModuleList([
            FiLMConvNeXtV2Block(cout, cond_dim, kernel_size=kernel_size, drop_path=drop_path)
            for _ in range(depth)
        ])

    def forward(self, x, cond):
        x = self.proj(x)
        for blk in self.blocks:
            x = blk(x, cond)
        return x


class ConvNeXtV2SpecialistV16(nn.Module):
    def __init__(self, cfg, grid, static_norm):
        super().__init__()
        w = int(cfg.get('width', 44))
        cw = int(cfg.get('coarse_w', 56))
        sm_ch = int(cfg.get('static_map_ch', 10))
        dp = float(cfg.get('drop_path', 0.08))
        d2 = float(cfg.get('drop2d', 0.12))
        self.target_mode = str(cfg.get('target_mode', 'wind_priority'))

        self.register_buffer('grid', torch.as_tensor(grid, dtype=torch.float32))
        self.register_buffer('static_norm', torch.as_tensor(static_norm, dtype=torch.float32).unsqueeze(0))
        self.register_buffer('s_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 4))

        cond_dim = 64
        self.cond_mlp = nn.Sequential(nn.Linear(32, cond_dim), nn.GELU(), nn.Linear(cond_dim, cond_dim), nn.GELU())

        self.c_stem = nn.Sequential(nn.Conv2d(cfg['c_coarse'], cw, 3, padding=1), LayerNorm2d(cw))
        self.c_blk1 = FiLMConvNeXtV2Block(cw, cond_dim, kernel_size=5, drop_path=0.0)
        self.c_attn = SpatialSelfAttention(cw, 17, 13, heads=4)
        self.c_blk2 = FiLMConvNeXtV2Block(cw, cond_dim, kernel_size=5, drop_path=dp * 0.5)
        self.spatial_map = nn.Parameter(torch.zeros(1, sm_ch, 70, 35))
        nn.init.trunc_normal_(self.spatial_map, std=0.02)

        in_fine = cw + cfg['c_fine'] + cfg['c_static'] + sm_ch
        w1 = w
        w2 = ((int(w * 1.5) + 7) // 8) * 8
        w3 = w * 2
        w4 = ((int(w * 2.5) + 7) // 8) * 8

        self.f_stem = nn.Sequential(nn.Conv2d(in_fine, w1, 1), LayerNorm2d(w1))
        self.drop2d = nn.Dropout2d(d2)
        self.e1 = ConvNeXtV2Stage(w1, w1, cond_dim, depth=1, kernel_size=7, drop_path=dp * 0.25)
        self.e2 = ConvNeXtV2Stage(w1, w2, cond_dim, depth=2, kernel_size=7, drop_path=dp * 0.5)
        self.e3 = ConvNeXtV2Stage(w2, w3, cond_dim, depth=2, kernel_size=5, drop_path=dp * 0.75)

        self.bot_in = ConvNeXtV2Stage(w3, w4, cond_dim, depth=1, kernel_size=5, drop_path=dp)
        self.bot_attn = SpatialSelfAttention(w4, 9, 5, heads=4)
        self.bot_out = ConvNeXtV2Stage(w4, w4, cond_dim, depth=1, kernel_size=5, drop_path=dp)

        self.u3 = ConvNeXtV2Stage(w4 + w3, w3, cond_dim, depth=2, kernel_size=5, drop_path=dp * 0.5)
        self.u2 = ConvNeXtV2Stage(w3 + w2, w2, cond_dim, depth=2, kernel_size=7, drop_path=dp * 0.25)
        self.u1 = ConvNeXtV2Stage(w2 + w1, w1, cond_dim, depth=1, kernel_size=7, drop_path=0.0)

        out_ch = 2 if self.target_mode == 'thermo_only' else 4
        self.head_rest = nn.Conv2d(w1, out_ch, 1)
        self.head_00 = nn.Conv2d(w1, out_ch, 1)
        nn.init.zeros_(self.head_rest.weight); nn.init.zeros_(self.head_rest.bias)
        nn.init.zeros_(self.head_00.weight); nn.init.zeros_(self.head_00.bias)

    def forward(self, x_coarse, x_fine, syn_vec, hours_utc, lead_00):
        B = x_coarse.shape[0]
        cond = self.cond_mlp(build_clock_features(hours_utc, lead_00))
        c = self.c_blk2(self.c_attn(self.c_blk1(self.c_stem(x_coarse), cond)), cond)
        c_up = F.grid_sample(c, self.grid.expand(B, -1, -1, -1), mode='bilinear', align_corners=True)
        x = torch.cat([c_up, x_fine, self.static_norm.expand(B, -1, -1, -1), self.spatial_map.expand(B, -1, -1, -1)], dim=1)
        x = F.pad(x, (2, 3, 1, 1), mode='replicate')  # 72x40

        e1 = self.e1(self.f_stem(x), cond)
        e2 = self.e2(F.avg_pool2d(self.drop2d(e1), 2), cond)
        e3 = self.e3(F.avg_pool2d(self.drop2d(e2), 2), cond)
        b = self.bot_out(self.bot_attn(self.bot_in(F.avg_pool2d(e3, 2), cond)), cond)

        d3 = self.u3(torch.cat([F.interpolate(b, size=e3.shape[2:], mode='bilinear', align_corners=False), e3], dim=1), cond)
        d2 = self.u2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1), cond)
        d1 = self.u1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1), cond)
        d1 = d1[:, :, 1:71, 2:37]

        is00 = (hours_utc == 0).float().view(-1, 1, 1, 1)
        r = (is00 * self.head_00(d1) + (1.0 - is00) * self.head_rest(d1)).permute(0, 2, 3, 1)
        return r * (self.s_scale[..., 0:2] if self.target_mode == 'thermo_only' else self.s_scale)


# ---------------------------------------------------------------------------
# 3) TopoMeshGNNV16 (Directed Terrain-Advection Graph Net on features_v10)
# ---------------------------------------------------------------------------
class TopoMeshGNNV16(nn.Module):
    def __init__(self, cfg, grid, static_norm):
        super().__init__()
        dim = int(cfg.get('width', 64))
        cw = int(cfg.get('coarse_w', 52))
        edge_dim = int(cfg.get('edge_dim', 24))
        n_layers = int(cfg.get('n_layers', 6))
        sm_ch = int(cfg.get('static_map_ch', 10))
        dp = float(cfg.get('drop_path', 0.08))
        d2 = float(cfg.get('drop2d', 0.10))
        self.target_mode = str(cfg.get('target_mode', 'wind_priority'))

        self.register_buffer('grid', torch.as_tensor(grid, dtype=torch.float32))
        self.register_buffer('static_norm', torch.as_tensor(static_norm, dtype=torch.float32).unsqueeze(0))
        self.register_buffer('s_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 4))
        self.register_buffer('static_edges', _build_static_edge_tensors(static_norm[0]))

        self.spatial_map = nn.Parameter(torch.zeros(1, sm_ch, 70, 35))
        nn.init.trunc_normal_(self.spatial_map, std=0.02)

        cond_dim = 64
        self.cond_mlp = nn.Sequential(nn.Linear(32, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())
        self.c_enc = nn.Sequential(
            nn.Conv2d(cfg['c_coarse'], cw, 3, padding=1, bias=False), make_group_norm(cw), nn.GELU(),
            nn.Conv2d(cw, cw, 3, padding=1, bias=False), make_group_norm(cw), nn.GELU(),
        )
        self.c_attn = SpatialSelfAttention(cw, 17, 13, heads=4)
        self.edge_enc = nn.Sequential(
            nn.Conv2d(9, edge_dim, 1, bias=False), make_group_norm(edge_dim), nn.SiLU(),
            nn.Conv2d(edge_dim, edge_dim, 1),
        )
        in_node = cw + cfg['c_fine'] + cfg['c_static'] + sm_ch
        self.node_stem = nn.Sequential(nn.Conv2d(in_node, dim, 1, bias=False), make_group_norm(dim), nn.GELU())
        self.mp_blocks = nn.ModuleList([
            EdgeConditionedMPBlock(
                dim=dim, edge_dim=edge_dim, cond_dim=cond_dim, offsets=MESH_OFFSETS,
                drop_path=dp * (i + 1) / max(n_layers, 1), drop2d=d2,
            )
            for i in range(n_layers)
        ])
        self.mid_idx = n_layers // 2
        self.global_attn = SpatialSelfAttention(dim, 18, 9, heads=4)
        self.global_fuse = nn.Sequential(nn.Conv2d(dim * 2, dim, 1, bias=False), make_group_norm(dim), nn.GELU())

        out_ch = 2 if self.target_mode == 'thermo_only' else 4
        def _head(oc):
            return nn.Sequential(nn.Conv2d(dim, dim, 1, bias=False), make_group_norm(dim), nn.GELU(), nn.Conv2d(dim, oc, 1))
        self.head_rest = _head(out_ch)
        self.head_00 = _head(out_ch)
        nn.init.zeros_(self.head_rest[-1].weight); nn.init.zeros_(self.head_rest[-1].bias)
        nn.init.zeros_(self.head_00[-1].weight); nn.init.zeros_(self.head_00[-1].bias)

    def _build_dynamic_edges(self, x_fine):
        B, _, H, W = x_fine.shape
        rh, t, u, v = x_fine[:, 0:1], x_fine[:, 1:2], x_fine[:, 2:3], x_fine[:, 3:4]
        K = len(MESH_OFFSETS)
        se = self.static_edges  # (K, 5, H, W)
        dyn_list = []
        for k, (dr, dc) in enumerate(MESH_OFFSETS):
            ux = se[k:k + 1, 0:1]
            uy = se[k:k + 1, 1:2]
            u_j = _shift_2d(u, dr, dc)
            v_j = _shift_2d(v, dr, dc)
            t_j = _shift_2d(t, dr, dc)
            rh_j = _shift_2d(rh, dr, dc)
            u_mid = 0.5 * (u + u_j)
            v_mid = 0.5 * (v + v_j)
            w_dot = u_mid * ux + v_mid * uy
            w_crs = -u_mid * uy + v_mid * ux
            dt_e = t_j - t
            drh_e = rh_j - rh
            se_b = se[k:k + 1].expand(B, -1, -1, -1)
            dyn_list.append(torch.cat([se_b, w_dot, w_crs, dt_e, drh_e], dim=1))
        raw_e = torch.stack(dyn_list, dim=1)  # (B, K, 9, H, W)
        return self.edge_enc(raw_e.reshape(B * K, 9, H, W)).reshape(B, K, -1, H, W)

    def forward(self, x_coarse, x_fine, syn_vec, hours_utc, lead_00):
        B = x_coarse.shape[0]
        cond = self.cond_mlp(build_clock_features(hours_utc, lead_00))
        c = self.c_attn(self.c_enc(x_coarse))
        c_up = F.grid_sample(c, self.grid.expand(B, -1, -1, -1), mode='bilinear', align_corners=True)
        h = self.node_stem(torch.cat([c_up, x_fine, self.static_norm.expand(B, -1, -1, -1), self.spatial_map.expand(B, -1, -1, -1)], dim=1))
        e_feats = self._build_dynamic_edges(x_fine)

        for idx, blk in enumerate(self.mp_blocks):
            h = blk(h, e_feats, cond)
            if idx == self.mid_idx - 1:
                g = F.adaptive_avg_pool2d(h, (18, 9))
                g = self.global_attn(g)
                g_up = F.interpolate(g, size=(70, 35), mode='bilinear', align_corners=False)
                h = self.global_fuse(torch.cat([h, g_up], dim=1))

        is00 = (hours_utc == 0).float().view(-1, 1, 1, 1)
        r = (is00 * self.head_00(h) + (1.0 - is00) * self.head_rest(h)).permute(0, 2, 3, 1)
        return r * (self.s_scale[..., 0:2] if self.target_mode == 'thermo_only' else self.s_scale)


def build_spec_uno_v16(cfg, grid, static_norm):
    return SpectralUNOSpecialistV16(cfg, grid, static_norm)


def build_spec_convnext_v16(cfg, grid, static_norm):
    return ConvNeXtV2SpecialistV16(cfg, grid, static_norm)


def build_topomesh_v16(cfg, grid, static_norm):
    return TopoMeshGNNV16(cfg, grid, static_norm)


# ---------------------------------------------------------------------------
# Unified Frame Trainer for all v16 Orthogonal Specialists
# ---------------------------------------------------------------------------
def train_ortho_v16(
    arch_name,
    target_mode='wind_priority',  # 'wind_priority' or 'thermo_only'
    split='dev',
    seed=0,
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    feat_version='v10',
    base_mode='xi',
    causal_mode=False,
    width=44,
    coarse_w=56,
    n_layers=6,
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
        target_mode=target_mode,
        width=width,
        coarse_w=coarse_w,
        n_layers=n_layers,
        static_map_ch=10,
        drop_path=0.08,
        drop2d=0.12,
    )
    builders = {
        'SpectralUNOSpecialistV16': build_spec_uno_v16,
        'ConvNeXtV2SpecialistV16': build_spec_convnext_v16,
        'TopoMeshGNNV16': build_topomesh_v16,
    }
    model = builders[arch_name](mcfg, sfeat['grid'], sfeat['norm']).to(device)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_tr = len(bundle['xc_tr'])
    steps_per_ep = math.ceil(n_tr / batch_size)
    total_steps = epochs * steps_per_ep
    warmup = max(2 * steps_per_ep, 20)

    def lr_lambda(st_i):
        if st_i < warmup:
            return float(st_i + 1) / float(warmup)
        prog = float(st_i - warmup) / float(max(total_steps - warmup, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler('cuda', init_scale=2**12, enabled=(device == 'cuda'))
    crit = (
        ThermoOnlyPhysicsLoss(grad_t_w=0.03).to(device)
        if target_mode == 'thermo_only'
        else WindPriorityPhysicsLoss(var_weights=(0.10, 0.15, 0.375, 0.375), spd_w=0.02, grad_w=0.01).to(device)
    )

    xc_t = torch.from_numpy(bundle['xc_tr']).to(device)
    xf_t = torch.from_numpy(bundle['xf_tr']).pin_memory()
    sv_t = torch.from_numpy(bundle['sv_tr']).to(device)
    b_t = torch.from_numpy(bundle['b_tr']).to(device)
    y_t = torch.from_numpy(bundle['y_tr']).to(device)
    h_t = torch.from_numpy(bundle['h_tr']).long().to(device)
    l_t = torch.from_numpy(bundle['l_tr']).float().to(device)

    ema_p = list(ema.parameters())
    mod_p = list(model.parameters())
    tag = name or f'{arch_name}_{target_mode}'

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n_tr)
        pg, pc = torch.from_numpy(perm).to(device), torch.from_numpy(perm)
        ep_l, nb = 0.0, 0
        for i in range(0, n_tr, batch_size):
            ig, ic = pg[i:i + batch_size], pc[i:i + batch_size]
            xc = xc_t[ig] + noise_std * torch.randn_like(xc_t[ig])
            xf = xf_t[ic].to(device, non_blocking=True)
            xf = xf + noise_std * torch.randn_like(xf)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                raw = model(xc, xf, sv_t[ig], h_t[ig], l_t[ig]).float()
                pred = apply_supreme_v16_output(b_t[ig], raw, target_mode)
                if target_mode == 'thermo_only':
                    loss = crit(pred[..., 0:2], y_t[ig, ..., 0:2])
                else:
                    loss = crit(pred, y_t[ig])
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

        if ep in (0, epochs // 2, epochs - 1):
            print(f'[{tag} {split} s{seed}] ep {ep+1}/{epochs} loss={ep_l/max(nb,1):.4f} ({time.time()-t0:.1f}s)', flush=True)

    # Validation OOF
    if bundle.get('xc_va') is not None:
        ema.eval()
        xc_v = torch.from_numpy(bundle['xc_va'])
        xf_v = torch.from_numpy(bundle['xf_va'])
        sv_v = torch.from_numpy(bundle['sv_va'])
        h_v = torch.from_numpy(bundle['h_va']).long()
        l_v = torch.from_numpy(bundle['l_va']).float()
        b_v = torch.from_numpy(bundle['b_va'])
        preds = []
        with torch.inference_mode():
            for i in range(0, len(xc_v), 16):
                with torch.amp.autocast('cuda', enabled=False):
                    r = ema(
                        xc_v[i:i + 16].to(device), xf_v[i:i + 16].to(device),
                        sv_v[i:i + 16].to(device), h_v[i:i + 16].to(device), l_v[i:i + 16].to(device),
                    ).float()
                    p = apply_supreme_v16_output(b_v[i:i + 16].to(device), r, target_mode).cpu().numpy()
                preds.append(p)
        pred_va = np.clip(np.concatenate(preds, axis=0).astype(np.float32), bundle['lo_clip'], bundle['hi_clip'])
        res = evaluate_predictions(pred_va, bundle['y_va'], bundle['ts_va'], label=f'{tag}_{split}_s{seed}')
        print('  ' + format_eval(res), flush=True)
        if save_oof:
            oof_dir = os.path.join(AQUI, 'oof')
            os.makedirs(oof_dir, exist_ok=True)
            np.save(os.path.join(oof_dir, f'{tag}_{split}_s{seed}.npy'), pred_va)

    if save_ckpt:
        m_dir = os.path.join(RAIZ, 'models', 'v4')
        os.makedirs(m_dir, exist_ok=True)
        ckpt_path = os.path.join(m_dir, f'{tag}_{split}_s{seed}.pt')
        payload = {
            'arch': arch_name,
            'cfg': mcfg,
            'norm': bundle['norm'],
            'lo_clip': bundle['lo_clip'],
            'hi_clip': bundle['hi_clip'],
            'state_dict': {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in ema.state_dict().items()},
        }
        if bundle.get('hbias_map') is not None:
            payload['hbias_map'] = bundle['hbias_map']
        torch.save(payload, ckpt_path)
        print(f'Saved checkpoint {ckpt_path}', flush=True)
