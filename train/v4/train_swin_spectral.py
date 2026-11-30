"""Family 6: SwinSpectralResUNet — Hybrid Dual-Grid (17x13 Synoptic Attention+FFT + 70x35 Multi-Scale
Spectral-Attention SE-ResUNet) with Synoptic FiLM Conditioning & Separate Thermo/Wind Heads.

Built inside v4/v5's unified trainer_base pipeline so it plugs directly into optimize_blend & generate_submission_v4.
"""
import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import S_SCALE, eval_to_log_row, evaluate_predictions, format_eval, get_split_masks, load_raw_data, log_experiment
from train.v4.train_resunet import FiLMResBlock
from train.v4.train_spectral_uno import SpectralConv2d
from train.v4.trainer_base import (
    SpatialSelfAttention,
    build_clock_features,
    make_group_norm,
    prepare_frame_split_data,
    train_frame_model,
)


class SpectralMixBlock(nn.Module):
    """Combines 2D FFT global mode mixing with local 3x3 conv + FiLM modulation."""
    def __init__(self, dim, cond_dim, m1, m2, drop2d=0.10):
        super().__init__()
        self.spec = SpectralConv2d(dim, dim, m1, m2)
        self.local = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm = make_group_norm(dim)
        self.film = nn.Linear(cond_dim, 2 * dim)
        self.drop = nn.Dropout2d(drop2d) if drop2d > 0.0 else nn.Identity()

    def forward(self, x, cond):
        h = self.norm(self.spec(x) + self.local(x))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = F.silu(h * (1.0 + gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1))
        return x + self.drop(h)


class SwinSpectralResUNet(nn.Module):
    def __init__(
        self,
        c_coarse,
        c_fine,
        c_static,
        syn_dim,
        grid,
        static_norm,
        width=48,
        coarse_w=64,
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

        cond_dim = 80
        self.cond_mlp = nn.Sequential(
            nn.Linear(32 + syn_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # Synoptic 17x13: Conv + FiLM + Global Attention + Spectral Mix
        self.c_stem = nn.Sequential(nn.Conv2d(c_coarse, coarse_w, 3, padding=1), make_group_norm(coarse_w), nn.SiLU())
        self.c_blk1 = FiLMResBlock(coarse_w, coarse_w, cond_dim, drop_path=0.0, drop2d=drop2d * 0.5)
        self.c_attn = SpatialSelfAttention(coarse_w, 17, 13, heads=4)
        self.c_spec = SpectralMixBlock(coarse_w, cond_dim, m1=8, m2=6, drop2d=drop2d * 0.5)

        self.spatial_map = nn.Parameter(torch.zeros(1, static_map_ch, 70, 35))

        in_fine = coarse_w + c_fine + c_static + static_map_ch
        w1 = width
        w2 = ((int(width * 1.5) + 7) // 8) * 8
        w3 = width * 2
        w4 = ((int(width * 2.5) + 7) // 8) * 8

        self.f_stem = nn.Sequential(nn.Conv2d(in_fine, w1, 1), make_group_norm(w1), nn.SiLU())
        self.e1 = FiLMResBlock(w1, w1, cond_dim, drop_path=0.0, drop2d=0.0)

        self.e2a = FiLMResBlock(w1, w2, cond_dim, drop_path=drop_path * 0.4, drop2d=drop2d * 0.5)
        self.e2_spec = SpectralMixBlock(w2, cond_dim, m1=16, m2=10, drop2d=drop2d * 0.5)

        self.e3a = FiLMResBlock(w2, w3, cond_dim, drop_path=drop_path * 0.7, drop2d=drop2d)
        self.e3_attn = SpatialSelfAttention(w3, 18, 10, heads=4)

        self.bot1 = FiLMResBlock(w3, w4, cond_dim, drop_path=drop_path, drop2d=drop2d)
        self.bot_attn = SpatialSelfAttention(w4, 9, 5, heads=4)
        self.bot2 = FiLMResBlock(w4, w4, cond_dim, drop_path=drop_path, drop2d=drop2d)

        self.u3 = FiLMResBlock(w4 + w3, w3, cond_dim, drop_path=drop_path * 0.5, drop2d=drop2d * 0.5)
        self.u2 = FiLMResBlock(w3 + w2, w2, cond_dim, drop_path=drop_path * 0.25, drop2d=drop2d * 0.5)
        self.u1 = FiLMResBlock(w2 + w1, w1, cond_dim, drop_path=0.0, drop2d=0.0)

        # Specialized Thermo (RH, T) and Wind (U, V) heads
        self.head_rt_rest = nn.Sequential(nn.Conv2d(w1, w1 // 2, 3, padding=1), nn.SiLU(), nn.Conv2d(w1 // 2, 2, 1))
        self.head_uv_rest = nn.Sequential(nn.Conv2d(w1, w1 // 2, 3, padding=1), nn.SiLU(), nn.Conv2d(w1 // 2, 2, 1))
        for m in (self.head_rt_rest[-1], self.head_uv_rest[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

        if dual_head:
            self.head_00 = nn.Conv2d(w1, 4, 1)
            nn.init.zeros_(self.head_00.weight)
            nn.init.zeros_(self.head_00.bias)

    def forward(self, x_coarse, x_fine, syn_vec, hours_utc, lead_00):
        B = x_coarse.shape[0]
        cond = self.cond_mlp(torch.cat([build_clock_features(hours_utc, lead_00), syn_vec], dim=1))

        fc = self.c_stem(x_coarse)
        fc = self.c_blk1(fc, cond)
        fc = self.c_attn(fc)
        fc = self.c_spec(fc, cond)
        fc_wrf = F.grid_sample(fc, self.grid.expand(B, -1, -1, -1), mode='bilinear', align_corners=True)

        x = torch.cat([
            fc_wrf, x_fine,
            self.static_norm.expand(B, -1, -1, -1),
            self.spatial_map.expand(B, -1, -1, -1),
        ], dim=1)
        x = F.pad(x, (2, 3, 1, 1), mode='replicate')  # 72x40

        e1 = self.e1(self.f_stem(x), cond)
        e2 = self.e2_spec(self.e2a(F.avg_pool2d(e1, 2), cond), cond)       # 36x20
        e3 = self.e3_attn(self.e3a(F.avg_pool2d(e2, 2), cond))             # 18x10
        b = self.bot2(self.bot_attn(self.bot1(F.avg_pool2d(e3, 2), cond)), cond)  # 9x5

        d3 = self.u3(torch.cat([F.interpolate(b, size=e3.shape[2:], mode='bilinear', align_corners=False), e3], dim=1), cond)
        d2 = self.u2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1), cond)
        feat = self.u1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1), cond)[:, :, 1:-1, 2:-3]

        out_rest = torch.cat([self.head_rt_rest(feat), self.head_uv_rest(feat)], dim=1)
        if self.dual_head:
            out_00 = self.head_00(feat)
            m00 = (hours_utc == 0).view(B, 1, 1, 1)
            out = torch.where(m00, out_00, out_rest)
        else:
            out = out_rest
        return out.permute(0, 2, 3, 1) * self.s_scale


def build_swin_spectral(cfg, grid, static_norm):
    return SwinSpectralResUNet(
        c_coarse=cfg['c_coarse'],
        c_fine=cfg['c_fine'],
        c_static=cfg['c_static'],
        syn_dim=cfg['syn_dim'],
        grid=grid,
        static_norm=static_norm,
        width=cfg.get('width', 48),
        coarse_w=cfg.get('coarse_w', 64),
        static_map_ch=cfg.get('static_map_ch', 8),
        drop_path=cfg.get('drop_path', 0.08),
        drop2d=cfg.get('drop2d', 0.12),
        dual_head=cfg.get('dual_head', True),
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bloque', choices=['dev', 'hold', 'full'], required=True)
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--offsets', default='-6,-3,-2,-1,0,1,2,3,6')
    ap.add_argument('--causal', action='store_true')
    ap.add_argument('--width', type=int, default=48)
    ap.add_argument('--coarse_w', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--save_oof', action='store_true')
    ap.add_argument('--save_ckpt', action='store_true')
    args = ap.parse_args()

    offs = tuple(int(x) for x in args.offsets.split(','))
    bundle = prepare_frame_split_data(
        split=args.bloque, offsets=offs, causal_mode=args.causal, base_mode='xi',
        data_dir=os.path.join(RAIZ, 'data'),
    )
    model_cfg = dict(
        width=args.width, coarse_w=args.coarse_w, static_map_ch=8,
        drop_path=0.08, drop2d=0.12, dual_head=True,
    )
    import glob
    oof_dir = os.path.join(AQUI, 'oof')
    for s in range(args.seeds):
        oof_p = os.path.join(oof_dir, f'swinspec_{args.bloque}_s{s}.npy')
        if args.save_oof and args.bloque != 'full' and os.path.exists(oof_p):
            print(f'[skip] swinspec {args.bloque} s{s}', flush=True)
            continue
        train_frame_model(
            build_swin_spectral, 'SwinSpectralResUNet', model_cfg, bundle,
            split=args.bloque, seed=s, offsets=offs, causal_mode=args.causal,
            base_mode='xi', loss_kind='metric', mse_mix=0.0, scored_boost=1.0,
            epochs=args.epochs, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09,
            name='swinspec', save_oof=args.save_oof, save_ckpt=args.save_ckpt, use_amp=True,
            notes=f'SwinSpectralResUNet w={args.width},ep={args.epochs},causal={args.causal}',
        )

    if args.bloque != 'full':
        paths = sorted(glob.glob(os.path.join(oof_dir, f'swinspec_{args.bloque}_s*.npy')))
        if paths:
            _, Y_tr, ts_tr, _, _, _ = load_raw_data(os.path.join(RAIZ, 'data'))
            tr_m, va_m, _ = get_split_masks(ts_tr, args.bloque)
            lo, hi = Y_tr[tr_m].min(axis=(0, 1, 2)), Y_tr[tr_m].max(axis=(0, 1, 2))
            ens = np.clip(np.mean([np.load(p).astype(np.float64) for p in paths], axis=0), lo, hi).astype(np.float32)
            ev = evaluate_predictions(ens, Y_tr[va_m], ts_tr[va_m], label=f'swinspec_ens{len(paths)}_{args.bloque}')
            print('>>> ' + format_eval(ev), flush=True)
            log_experiment(os.path.join(AQUI, 'experiment_log.csv'), eval_to_log_row(ev, args.bloque, 0.0, f'{len(paths)}-seed SwinSpectralResUNet'))
