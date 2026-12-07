"""Family v7-D: SpectralFNOv7 — 2D Fourier Neural Operator + Coarse Synoptic Encoder
integrated into the v4/v7 leak-free pipeline (v6 physical features, full temporal window
(-6..+6), synoptic importance weighting, and pure 03-21 UTC focus).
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

from train.spectral_fno_3km import SpectralConv2d
from train.v4.common import S_SCALE
from train.v4.train_resunet import FiLMResBlock
from train.v4.trainer_base import (
    SpatialSelfAttention,
    build_clock_features,
    make_group_norm,
    prepare_frame_split_data,
    train_frame_model,
)


class SpectralFiLMBlockV7(nn.Module):
    def __init__(self, dim, cond_dim, modes1=20, modes2=12, drop=0.12):
        super().__init__()
        self.spec = SpectralConv2d(dim, dim, modes1=modes1, modes2=modes2)
        self.local = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm = make_group_norm(dim)
        self.film = nn.Linear(cond_dim, dim * 2)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x, cond):
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.spec(x) + self.local(x)
        h = self.norm(h)
        h = F.gelu(h * (1.0 + gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1))
        h = self.drop(h)
        return x + h


class SpectralFNOv7(nn.Module):
    def __init__(
        self,
        c_coarse,
        c_fine,
        c_static,
        syn_dim,
        grid,
        static_norm,
        width=64,
        coarse_w=48,
        n_blocks=5,
        drop=0.12,
        dual_head=False,
    ):
        super().__init__()
        self.register_buffer('grid', torch.from_numpy(grid))
        self.register_buffer('static_norm', torch.from_numpy(static_norm).unsqueeze(0))
        self.register_buffer('s_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 4))
        self.dual_head = dual_head

        cond_dim = 64
        self.cond_mlp = nn.Sequential(
            nn.Linear(32 + syn_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        self.c_stem = nn.Sequential(nn.Conv2d(c_coarse, coarse_w, 3, padding=1), make_group_norm(coarse_w), nn.GELU())
        self.c_blk1 = FiLMResBlock(coarse_w, coarse_w, cond_dim, drop_path=0.0, drop2d=drop * 0.5)
        self.c_attn = SpatialSelfAttention(coarse_w, 17, 13, heads=4)
        self.c_blk2 = FiLMResBlock(coarse_w, coarse_w, cond_dim, drop_path=0.0, drop2d=drop * 0.5)

        in_fine = coarse_w + c_fine + c_static
        self.f_stem = nn.Sequential(
            nn.Conv2d(in_fine, width, 3, padding=1),
            make_group_norm(width),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            SpectralFiLMBlockV7(width, cond_dim, modes1=20, modes2=12, drop=drop)
            for _ in range(n_blocks)
        ])
        self.head_rt = nn.Conv2d(width, 2, 1)
        self.head_uv = nn.Conv2d(width, 2, 1)
        for m in (self.head_rt, self.head_uv):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        if dual_head:
            self.head_00 = nn.Conv2d(width, 4, 1)
            nn.init.zeros_(self.head_00.weight)
            nn.init.zeros_(self.head_00.bias)

    def forward(self, x_coarse, x_fine, syn_vec, hours_utc, lead_00):
        B = x_coarse.shape[0]
        cond = self.cond_mlp(torch.cat([build_clock_features(hours_utc, lead_00), syn_vec], dim=1))
        fc = self.c_blk2(self.c_attn(self.c_blk1(self.c_stem(x_coarse), cond)), cond)
        fc_wrf = F.grid_sample(fc, self.grid.expand(B, -1, -1, -1), mode='bilinear', align_corners=True)

        x = torch.cat([fc_wrf, x_fine, self.static_norm.expand(B, -1, -1, -1)], dim=1)
        h = self.f_stem(x)
        for blk in self.blocks:
            h = blk(h, cond)
        out = torch.cat([self.head_rt(h), self.head_uv(h)], dim=1)
        if self.dual_head:
            out_00 = self.head_00(h)
            m00 = (hours_utc == 0).view(B, 1, 1, 1)
            out = torch.where(m00, out_00, out)
        return out.permute(0, 2, 3, 1) * self.s_scale


def build_spectral_fno_v7(cfg, grid, static_norm):
    return SpectralFNOv7(
        c_coarse=cfg['c_coarse'],
        c_fine=cfg['c_fine'],
        c_static=cfg['c_static'],
        syn_dim=cfg['syn_dim'],
        grid=grid,
        static_norm=static_norm,
        width=cfg.get('width', 64),
        coarse_w=cfg.get('coarse_w', 48),
        n_blocks=cfg.get('n_blocks', 5),
        drop=cfg.get('drop', 0.12),
        dual_head=cfg.get('dual_head', False),
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bloque', default='dev', choices=['dev', 'hold', 'full'])
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--epochs', type=int, default=35)
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--n_blocks', type=int, default=5)
    ap.add_argument('--save_oof', action='store_true')
    ap.add_argument('--save_ckpt', action='store_true')
    args = ap.parse_args()

    offs = (-6, -3, -2, -1, 0, 1, 2, 3, 6)
    bundle = prepare_frame_split_data(
        split=args.bloque,
        offsets=offs,
        causal_mode=False,
        base_mode='xi_hbias',
        feat_version='v6',
        iw_mode='synoptic',
        only_03_21=True,
        data_dir=os.path.join(RAIZ, 'data'),
    )
    model_cfg = dict(
        width=args.width,
        coarse_w=48,
        n_blocks=args.n_blocks,
        drop=0.12,
        dual_head=False,
    )
    for s in [int(x) for x in args.seeds.split(',')]:
        train_frame_model(
            model_builder=build_spectral_fno_v7,
            arch_name='SpectralFNOv7',
            model_cfg=model_cfg,
            bundle=bundle,
            split=args.bloque,
            seed=s,
            offsets=offs,
            causal_mode=False,
            base_mode='xi_hbias',
            loss_kind='metric',
            mse_mix=0.12,
            scored_boost=1.5,
            epochs=args.epochs,
            batch_size=32,
            lr=1.2e-3,
            wd=5e-2,
            noise_std=0.06,
            ema_decay=0.99,
            name=f'fno_v7_{args.bloque}_s{s}',
            save_oof=args.save_oof,
            save_ckpt=args.save_ckpt,
            use_amp=False,  # complexfft prefers fp32
            notes='SpectralFNOv7 fv=v6 iw=synoptic only0321',
        )
