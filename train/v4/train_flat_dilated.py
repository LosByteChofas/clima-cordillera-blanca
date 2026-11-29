"""Family 5 (v5): FlatPhysDilatedNet — Full-resolution (70x35) multi-scale dilated ResNet
without spatial downsampling, preserving sharp 3 km valley/ridge gradients (06-12 UTC
inversions & 21 UTC lee waves) while covering >90 km via dilations (1, 2, 4, 8).
"""
import argparse
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import S_SCALE
from train.v4.trainer_base import (
    DropPath,
    build_clock_features,
    make_group_norm,
    prepare_frame_split_data,
    train_frame_model,
)


class DilatedFiLMBlock(nn.Module):
    def __init__(self, dim, cond_dim, dilation=1, drop_path=0.0, drop2d=0.0):
        super().__init__()
        self.c1 = nn.Conv2d(dim, dim, 3, padding=dilation, dilation=dilation)
        self.n1 = make_group_norm(dim)
        self.drop = nn.Dropout2d(drop2d) if drop2d > 0.0 else nn.Identity()
        self.c2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.n2 = make_group_norm(dim)
        self.film = nn.Linear(cond_dim, 2 * dim)
        self.dp = DropPath(drop_path)

    def forward(self, x, cond):
        h = F.gelu(self.n1(self.c1(x)))
        g, b = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + g.unsqueeze(-1).unsqueeze(-1)) + b.unsqueeze(-1).unsqueeze(-1)
        h = self.drop(h)
        h = self.n2(self.c2(h))
        return x + self.dp(F.gelu(h))


class FlatPhysDilatedNet(nn.Module):
    def __init__(
        self,
        c_coarse,
        c_fine,
        c_static,
        syn_dim,
        grid,
        static_norm,
        width=48,
        coarse_w=48,
        static_map_ch=8,
        drop_path=0.08,
        drop2d=0.12,
        dual_head=True,
    ):
        super().__init__()
        self.register_buffer('grid', torch.from_numpy(grid))
        self.register_buffer('static_norm', torch.from_numpy(static_norm).unsqueeze(0))
        self.register_buffer('s_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 4))
        self.dual_head = dual_head

        cond_dim = 64
        self.cond_mlp = nn.Sequential(
            nn.Linear(32, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
        )

        # Coarse 17x13 encoder with dilation=1,2
        self.c_stem = nn.Sequential(nn.Conv2d(c_coarse, coarse_w, 3, padding=1), make_group_norm(coarse_w), nn.GELU())
        self.c_b1 = DilatedFiLMBlock(coarse_w, cond_dim, dilation=1, drop2d=drop2d * 0.5)
        self.c_b2 = DilatedFiLMBlock(coarse_w, cond_dim, dilation=2, drop2d=drop2d * 0.5)

        self.spatial_map = nn.Parameter(torch.zeros(1, static_map_ch, 70, 35))

        in_fine = coarse_w + c_fine + c_static + static_map_ch
        self.f_stem = nn.Sequential(nn.Conv2d(in_fine, width, 1), make_group_norm(width), nn.GELU())
        self.blocks = nn.ModuleList([
            DilatedFiLMBlock(width, cond_dim, dilation=1, drop_path=0.0, drop2d=0.0),
            DilatedFiLMBlock(width, cond_dim, dilation=2, drop_path=drop_path * 0.4, drop2d=drop2d * 0.5),
            DilatedFiLMBlock(width, cond_dim, dilation=4, drop_path=drop_path * 0.7, drop2d=drop2d),
            DilatedFiLMBlock(width, cond_dim, dilation=8, drop_path=drop_path, drop2d=drop2d),
            DilatedFiLMBlock(width, cond_dim, dilation=2, drop_path=drop_path * 0.5, drop2d=drop2d * 0.5),
            DilatedFiLMBlock(width, cond_dim, dilation=1, drop_path=0.0, drop2d=0.0),
        ])

        self.head_rest = nn.Conv2d(width, 4, 1)
        nn.init.zeros_(self.head_rest.weight)
        nn.init.zeros_(self.head_rest.bias)
        if dual_head:
            self.head_00 = nn.Conv2d(width, 4, 1)
            nn.init.zeros_(self.head_00.weight)
            nn.init.zeros_(self.head_00.bias)

    def forward(self, x_coarse, x_fine, syn_vec, hours_utc, lead_00):
        B = x_coarse.shape[0]
        cond = self.cond_mlp(build_clock_features(hours_utc, lead_00))
        fc = self.c_b2(self.c_b1(self.c_stem(x_coarse), cond), cond)
        fc_wrf = F.grid_sample(fc, self.grid.expand(B, -1, -1, -1), mode='bilinear', align_corners=True)

        x = torch.cat([
            fc_wrf,
            x_fine,
            self.static_norm.expand(B, -1, -1, -1),
            self.spatial_map.expand(B, -1, -1, -1),
        ], dim=1)
        h = self.f_stem(x)
        for blk in self.blocks:
            h = blk(h, cond)

        out_rest = self.head_rest(h)
        if self.dual_head:
            out_00 = self.head_00(h)
            is00 = (hours_utc == 0).to(h.dtype).view(B, 1, 1, 1)
            out = is00 * out_00 + (1.0 - is00) * out_rest
        else:
            out = out_rest
        return out.permute(0, 2, 3, 1) * self.s_scale


def build_flat_dilated(cfg, grid, static_norm):
    return FlatPhysDilatedNet(
        c_coarse=cfg['c_coarse'],
        c_fine=cfg['c_fine'],
        c_static=cfg['c_static'],
        syn_dim=cfg['syn_dim'],
        grid=grid,
        static_norm=static_norm,
        width=cfg.get('width', 48),
        coarse_w=cfg.get('coarse_w', 48),
        static_map_ch=cfg.get('static_map_ch', 8),
        drop_path=cfg.get('drop_path', 0.08),
        drop2d=cfg.get('drop2d', 0.12),
        dual_head=cfg.get('dual_head', True),
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nombre', default='flatdil')
    ap.add_argument('--bloque', default='dev')
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--offsets', default='-6,-3,-2,-1,0,1,2,3,6')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--width', type=int, default=48)
    ap.add_argument('--save_oof', action='store_true')
    ap.add_argument('--save_ckpt', action='store_true')
    args = ap.parse_args()

    offs = tuple(int(x) for x in args.offsets.split(','))
    bundle = prepare_frame_split_data(
        split=args.bloque, offsets=offs, causal_mode=False,
        base_mode='xi', compact_feats=True, data_dir=os.path.join(RAIZ, 'data'),
    )
    mcfg = dict(width=args.width, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.12, dual_head=True)
    train_frame_model(
        build_flat_dilated, 'FlatPhysDilatedNet', mcfg, bundle,
        split=args.bloque, seed=args.semilla, offsets=offs, causal_mode=False,
        base_mode='xi', loss_kind='metric', mse_mix=0.0,
        epochs=args.epochs, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09,
        ema_decay=0.99, name=args.nombre, save_oof=args.save_oof, save_ckpt=args.save_ckpt,
        notes=f'FlatPhysDilatedNet w={args.width},ep={args.epochs}',
    )
