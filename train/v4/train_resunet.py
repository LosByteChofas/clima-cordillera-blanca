"""Family 1: PhysResUNet — Dual-grid Coarse (17x13 Attention+ResNet) + Fine (70x35 SE-ResUNet
with FiLM clock/synoptic conditioning & 9x5 bottleneck self-attention), trained with
exact physical Kaggle metric loss.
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
    SpatialSelfAttention,
    build_clock_features,
    make_group_norm,
    prepare_frame_split_data,
    train_frame_model,
)


class SEBlock(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        h = max(c // r, 8)
        self.fc = nn.Sequential(
            nn.Linear(c, h),
            nn.SiLU(),
            nn.Linear(h, c),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x.mean(dim=(2, 3))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class FiLMResBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim, drop_path=0.0, drop2d=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm1 = make_group_norm(cout)
        self.drop = nn.Dropout2d(drop2d) if drop2d > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.norm2 = make_group_norm(cout)
        self.film = nn.Linear(cond_dim, 2 * cout)
        self.se = SEBlock(cout)
        self.dp = DropPath(drop_path)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        h = F.silu(self.norm1(self.conv1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1)
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        h = self.se(F.silu(h))
        return self.skip(x) + self.dp(h)


class PhysResUNet(nn.Module):
    def __init__(
        self,
        c_coarse,
        c_fine,
        c_static,
        syn_dim,
        grid,
        static_norm,
        width=36,
        coarse_w=48,
        static_map_ch=8,
        drop_path=0.08,
        drop2d=0.10,
        use_attn=True,
        use_syn_cond=False,
        dual_head=True,
    ):
        super().__init__()
        self.register_buffer('grid', torch.from_numpy(grid))
        self.register_buffer('static_norm', torch.from_numpy(static_norm).unsqueeze(0))
        self.register_buffer('s_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 4))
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

        self.c_stem = nn.Sequential(nn.Conv2d(c_coarse, coarse_w, 3, padding=1), make_group_norm(coarse_w), nn.SiLU())
        self.c_blk1 = FiLMResBlock(coarse_w, coarse_w, cond_dim, drop_path=0.0, drop2d=drop2d * 0.5)
        self.c_attn = SpatialSelfAttention(coarse_w, 17, 13, heads=4) if use_attn else nn.Identity()
        self.c_blk2 = FiLMResBlock(coarse_w, coarse_w, cond_dim, drop_path=0.0, drop2d=drop2d * 0.5)

        # Zero-initialized spatial map so pixel bias only activates where genuinely needed
        self.spatial_map = nn.Parameter(torch.zeros(1, static_map_ch, 70, 35))

        in_fine = coarse_w + c_fine + c_static + static_map_ch
        w1 = width
        w2 = ((int(width * 1.5) + 7) // 8) * 8
        w3 = width * 2
        w4 = ((int(width * 2.5) + 7) // 8) * 8

        self.f_stem = nn.Sequential(nn.Conv2d(in_fine, w1, 1), make_group_norm(w1), nn.SiLU())
        self.e1 = FiLMResBlock(w1, w1, cond_dim, drop_path=0.0, drop2d=0.0)

        self.e2a = FiLMResBlock(w1, w2, cond_dim, drop_path=drop_path * 0.4, drop2d=drop2d * 0.5)
        self.e2b = FiLMResBlock(w2, w2, cond_dim, drop_path=drop_path * 0.4, drop2d=drop2d * 0.5)

        self.e3a = FiLMResBlock(w2, w3, cond_dim, drop_path=drop_path * 0.7, drop2d=drop2d)
        self.e3b = FiLMResBlock(w3, w3, cond_dim, drop_path=drop_path * 0.7, drop2d=drop2d)

        self.bot1 = FiLMResBlock(w3, w4, cond_dim, drop_path=drop_path, drop2d=drop2d)
        self.bot_attn = SpatialSelfAttention(w4, 9, 5, heads=4) if use_attn else nn.Identity()
        self.bot2 = FiLMResBlock(w4, w4, cond_dim, drop_path=drop_path, drop2d=drop2d)

        self.u3 = FiLMResBlock(w4 + w3, w3, cond_dim, drop_path=drop_path * 0.5, drop2d=drop2d * 0.5)
        self.u2 = FiLMResBlock(w3 + w2, w2, cond_dim, drop_path=drop_path * 0.25, drop2d=drop2d * 0.5)
        self.u1 = FiLMResBlock(w2 + w1, w1, cond_dim, drop_path=0.0, drop2d=0.0)

        self.head_rest = nn.Conv2d(w1, 4, 1)
        nn.init.zeros_(self.head_rest.weight)
        nn.init.zeros_(self.head_rest.bias)
        if dual_head:
            self.head_00 = nn.Conv2d(w1, 4, 1)
            nn.init.zeros_(self.head_00.weight)
            nn.init.zeros_(self.head_00.bias)

    def forward(self, x_coarse, x_fine, syn_vec, hours_utc, lead_00):
        B = x_coarse.shape[0]
        clk = build_clock_features(hours_utc, lead_00)
        cond_in = torch.cat([clk, syn_vec], dim=1) if self.use_syn_cond else clk
        cond = self.cond_mlp(cond_in)

        fc = self.c_stem(x_coarse)
        fc = self.c_blk1(fc, cond)
        fc = self.c_attn(fc)
        fc = self.c_blk2(fc, cond)
        fc_wrf = F.grid_sample(fc, self.grid.expand(B, -1, -1, -1), mode='bilinear', align_corners=True)

        x = torch.cat([
            fc_wrf,
            x_fine,
            self.static_norm.expand(B, -1, -1, -1),
            self.spatial_map.expand(B, -1, -1, -1),
        ], dim=1)
        x = F.pad(x, (2, 3, 1, 1), mode='replicate')  # 72x40

        e1 = self.e1(self.f_stem(x), cond)
        e2 = self.e2b(self.e2a(F.avg_pool2d(e1, 2), cond), cond)
        e3 = self.e3b(self.e3a(F.avg_pool2d(e2, 2), cond), cond)
        b = self.bot2(self.bot_attn(self.bot1(F.avg_pool2d(e3, 2), cond)), cond)

        d3 = self.u3(torch.cat([F.interpolate(b, size=e3.shape[2:], mode='bilinear', align_corners=False), e3], dim=1), cond)
        d2 = self.u2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1), cond)
        feat = self.u1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1), cond)[:, :, 1:-1, 2:-3]

        out_rest = self.head_rest(feat)
        if self.dual_head:
            out_00 = self.head_00(feat)
            is00 = (hours_utc == 0).to(feat.dtype).view(B, 1, 1, 1)
            out = is00 * out_00 + (1.0 - is00) * out_rest
        else:
            out = out_rest
        return out.permute(0, 2, 3, 1) * self.s_scale


def build_resunet(cfg, grid, static_norm):
    return PhysResUNet(
        c_coarse=cfg['c_coarse'],
        c_fine=cfg['c_fine'],
        c_static=cfg['c_static'],
        syn_dim=cfg['syn_dim'],
        grid=grid,
        static_norm=static_norm,
        width=cfg.get('width', 36),
        coarse_w=cfg.get('coarse_w', 48),
        static_map_ch=cfg.get('static_map_ch', 8),
        drop_path=cfg.get('drop_path', 0.08),
        drop2d=cfg.get('drop2d', 0.10),
        use_attn=cfg.get('use_attn', True),
        use_syn_cond=cfg.get('use_syn_cond', False),
        dual_head=cfg.get('dual_head', True),
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nombre', default='resunet')
    ap.add_argument('--bloque', default='dev')
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--offsets', default='-6,-3,-2,-1,0,1,2,3,6')
    ap.add_argument('--causal', action='store_true')
    ap.add_argument('--base_mode', default='xi_hbias', choices=['xi', 'xi_hbias', 'ridge', 'clim'])
    ap.add_argument('--loss_kind', default='metric', choices=['metric', 'mse_s'])
    ap.add_argument('--mse_mix', type=float, default=0.1)
    ap.add_argument('--scored_boost', type=float, default=1.0)
    ap.add_argument('--width', type=int, default=36)
    ap.add_argument('--coarse_w', type=int, default=48)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    ap.add_argument('--wd', type=float, default=5e-2)
    ap.add_argument('--noise', type=float, default=0.06)
    ap.add_argument('--drop_path', type=float, default=0.08)
    ap.add_argument('--drop2d', type=float, default=0.10)
    ap.add_argument('--no_attn', action='store_true')
    ap.add_argument('--syn_cond', action='store_true')
    ap.add_argument('--no_dual_head', action='store_true')
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--save_oof', action='store_true')
    ap.add_argument('--save_ckpt', action='store_true')
    args = ap.parse_args()

    offs = tuple(int(x) for x in args.offsets.split(','))
    bundle = prepare_frame_split_data(
        split=args.bloque,
        offsets=offs,
        causal_mode=args.causal,
        base_mode=args.base_mode,
        data_dir=os.path.join(RAIZ, 'data'),
    )
    model_cfg = dict(
        width=args.width,
        coarse_w=args.coarse_w,
        static_map_ch=8,
        drop_path=args.drop_path,
        drop2d=args.drop2d,
        use_attn=not args.no_attn,
        use_syn_cond=args.syn_cond,
        dual_head=not args.no_dual_head,
    )
    notes = f'base={args.base_mode},loss={args.loss_kind},mix={args.mse_mix},boost={args.scored_boost},win={offs},w={args.width},ep={args.epochs}'
    train_frame_model(
        build_resunet,
        'PhysResUNet',
        model_cfg,
        bundle,
        split=args.bloque,
        seed=args.semilla,
        offsets=offs,
        causal_mode=args.causal,
        base_mode=args.base_mode,
        loss_kind=args.loss_kind,
        mse_mix=args.mse_mix,
        scored_boost=args.scored_boost,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        wd=args.wd,
        noise_std=args.noise,
        name=args.nombre,
        save_oof=args.save_oof,
        save_ckpt=args.save_ckpt,
        use_amp=args.amp,
        notes=notes,
    )
