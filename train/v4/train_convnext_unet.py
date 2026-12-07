"""Family 2: ConvNeXtUNet — Large-kernel (7x7 depthwise separable) ConvNeXt + LayerNorm
+ LayerScale + inverted MLP bottlenecks + FiLM clock/synoptic conditioning in a 4-level U-Net.
Provides strong inductive-bias diversity against standard 3x3 ResUNet on mesoscale wind/terrain flow.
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
    prepare_frame_split_data,
    train_frame_model,
)


class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        # Channels-first LayerNorm over C
        u = x.mean(dim=1, keepdim=True)
        s = (x - u).pow(2).mean(dim=1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight.view(1, -1, 1, 1) * x + self.bias.view(1, -1, 1, 1)


class FiLMConvNeXtBlock(nn.Module):
    def __init__(self, dim, cond_dim, kernel_size=7, expansion=3, drop_path=0.0):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = LayerNorm2d(dim)
        hidden = dim * expansion
        self.pw1 = nn.Conv2d(dim, hidden, 1)
        self.pw2 = nn.Conv2d(hidden, dim, 1)
        self.film = nn.Linear(cond_dim, 2 * dim)
        self.gamma_ls = nn.Parameter(torch.full((1, dim, 1, 1), 1e-2))
        self.dp = DropPath(drop_path)

    def forward(self, x, cond):
        h = self.norm(self.dwconv(x))
        g, b = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + g.unsqueeze(-1).unsqueeze(-1)) + b.unsqueeze(-1).unsqueeze(-1)
        h = self.pw2(F.gelu(self.pw1(h)))
        return x + self.dp(self.gamma_ls * h)


class ConvNeXtStage(nn.Module):
    def __init__(self, cin, cout, cond_dim, depth=2, kernel_size=7, drop_path=0.0):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(cin, cout, 1), LayerNorm2d(cout)) if cin != cout else nn.Identity()
        self.blocks = nn.ModuleList([
            FiLMConvNeXtBlock(cout, cond_dim, kernel_size=kernel_size, drop_path=drop_path)
            for _ in range(depth)
        ])

    def forward(self, x, cond):
        x = self.proj(x)
        for blk in self.blocks:
            x = blk(x, cond)
        return x


class ConvNeXtUNet(nn.Module):
    def __init__(
        self,
        c_coarse,
        c_fine,
        c_static,
        syn_dim,
        grid,
        static_norm,
        width=32,
        coarse_w=48,
        static_map_ch=8,
        drop_path=0.08,
        drop2d=0.10,
        use_attn=False,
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
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
        )

        # Coarse 17x13 encoder using 5x5 ConvNeXt
        self.c_stem = nn.Sequential(nn.Conv2d(c_coarse, coarse_w, 3, padding=1), LayerNorm2d(coarse_w))
        self.c_blk1 = FiLMConvNeXtBlock(coarse_w, cond_dim, kernel_size=5, drop_path=0.0)
        self.c_attn = SpatialSelfAttention(coarse_w, 17, 13, heads=4) if use_attn else nn.Identity()
        self.c_blk2 = FiLMConvNeXtBlock(coarse_w, cond_dim, kernel_size=5, drop_path=drop_path * 0.5)

        self.spatial_map = nn.Parameter(torch.zeros(1, static_map_ch, 70, 35))

        in_fine = coarse_w + c_fine + c_static + static_map_ch
        w1 = width
        w2 = ((int(width * 1.5) + 7) // 8) * 8
        w3 = width * 2
        w4 = ((int(width * 2.5) + 7) // 8) * 8

        self.f_stem = nn.Sequential(nn.Conv2d(in_fine, w1, 1), LayerNorm2d(w1))
        self.drop2d = nn.Dropout2d(drop2d) if drop2d > 0.0 else nn.Identity()
        self.e1 = ConvNeXtStage(w1, w1, cond_dim, depth=1, kernel_size=7, drop_path=drop_path * 0.25)
        self.e2 = ConvNeXtStage(w1, w2, cond_dim, depth=2, kernel_size=7, drop_path=drop_path * 0.5)
        self.e3 = ConvNeXtStage(w2, w3, cond_dim, depth=2, kernel_size=5, drop_path=drop_path * 0.75)

        self.bot_in = ConvNeXtStage(w3, w4, cond_dim, depth=1, kernel_size=5, drop_path=drop_path)
        self.bot_attn = SpatialSelfAttention(w4, 9, 5, heads=4) if use_attn else nn.Identity()
        self.bot_out = ConvNeXtStage(w4, w4, cond_dim, depth=1, kernel_size=5, drop_path=drop_path)

        self.u3 = ConvNeXtStage(w4 + w3, w3, cond_dim, depth=2, kernel_size=5, drop_path=drop_path * 0.5)
        self.u2 = ConvNeXtStage(w3 + w2, w2, cond_dim, depth=2, kernel_size=7, drop_path=drop_path * 0.25)
        self.u1 = ConvNeXtStage(w2 + w1, w1, cond_dim, depth=1, kernel_size=7, drop_path=0.0)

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

        fc = self.c_blk2(self.c_attn(self.c_blk1(self.c_stem(x_coarse), cond)), cond)
        fc_wrf = F.grid_sample(fc, self.grid.expand(B, -1, -1, -1), mode='bilinear', align_corners=True)

        x = torch.cat([
            fc_wrf,
            x_fine,
            self.static_norm.expand(B, -1, -1, -1),
            self.spatial_map.expand(B, -1, -1, -1),
        ], dim=1)
        x = F.pad(x, (2, 3, 1, 1), mode='replicate')  # 72x40

        e1 = self.e1(self.f_stem(x), cond)
        e2 = self.drop2d(self.e2(F.avg_pool2d(e1, 2), cond))
        e3 = self.drop2d(self.e3(F.avg_pool2d(e2, 2), cond))
        b = self.bot_out(self.bot_attn(self.drop2d(self.bot_in(F.avg_pool2d(e3, 2), cond))), cond)

        d3 = self.u3(torch.cat([F.interpolate(b, size=e3.shape[2:], mode='bilinear', align_corners=False), e3], dim=1), cond)
        d2 = self.u2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1), cond)
        d1 = self.u1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1), cond)
        feat = d1[:, :, 1:-1, 2:-3]

        out_rest = self.head_rest(feat)
        if self.dual_head:
            out_00 = self.head_00(feat)
            is00 = (hours_utc == 0).to(feat.dtype).view(B, 1, 1, 1)
            out = is00 * out_00 + (1.0 - is00) * out_rest
        else:
            out = out_rest
        return out.permute(0, 2, 3, 1) * self.s_scale


def build_convnext_unet(cfg, grid, static_norm):
    return ConvNeXtUNet(
        c_coarse=cfg['c_coarse'],
        c_fine=cfg['c_fine'],
        c_static=cfg['c_static'],
        syn_dim=cfg['syn_dim'],
        grid=grid,
        static_norm=static_norm,
        width=cfg.get('width', 32),
        coarse_w=cfg.get('coarse_w', 48),
        static_map_ch=cfg.get('static_map_ch', 8),
        drop_path=cfg.get('drop_path', 0.08),
        drop2d=cfg.get('drop2d', 0.10),
        use_attn=cfg.get('use_attn', False),
        use_syn_cond=cfg.get('use_syn_cond', False),
        dual_head=cfg.get('dual_head', True),
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nombre', default='convnext_unet')
    ap.add_argument('--bloque', default='dev')
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--offsets', default='-3,-2,-1,0,1,2,3')
    ap.add_argument('--causal', action='store_true')
    ap.add_argument('--base_mode', default='xi', choices=['xi', 'xi_hbias', 'ridge', 'clim'])
    ap.add_argument('--loss_kind', default='metric', choices=['metric', 'mse_s'])
    ap.add_argument('--mse_mix', type=float, default=0.1)
    ap.add_argument('--scored_boost', type=float, default=1.0)
    ap.add_argument('--width', type=int, default=32)
    ap.add_argument('--coarse_w', type=int, default=48)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    ap.add_argument('--wd', type=float, default=6e-2)
    ap.add_argument('--noise', type=float, default=0.08)
    ap.add_argument('--drop_path', type=float, default=0.08)
    ap.add_argument('--drop2d', type=float, default=0.10)
    ap.add_argument('--no_dual_head', action='store_true')
    ap.add_argument('--feat_version', default='v4', choices=['v4', 'v6'])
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
        compact_feats=True,
        feat_version=args.feat_version,
        data_dir=os.path.join(RAIZ, 'data'),
    )
    model_cfg = dict(
        width=args.width,
        coarse_w=args.coarse_w,
        static_map_ch=8,
        drop_path=args.drop_path,
        drop2d=args.drop2d,
        use_attn=False,
        use_syn_cond=False,
        dual_head=not args.no_dual_head,
    )
    notes = f'ConvNeXtUNet base={args.base_mode},loss={args.loss_kind},mix={args.mse_mix},win={offs},w={args.width},ep={args.epochs}'
    train_frame_model(
        build_convnext_unet,
        'ConvNeXtUNet',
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
