"""Family: STConvGRUResUNet — Bidirectional ConvGRU over temporal GFS sequence (17x13)
feeding a multi-scale FiLM SE-ResUNet (70x35) with split RH/T vs U/V heads.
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
from train.v4.train_resunet import FiLMResBlock
from train.v4.trainer_base import (
    SpatialSelfAttention,
    build_clock_features,
    make_group_norm,
    prepare_frame_split_data,
    train_frame_model,
)


class ConvGRUCell(nn.Module):
    def __init__(self, in_ch, hid_ch, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.gates = nn.Conv2d(in_ch + hid_ch, 2 * hid_ch, kernel_size, padding=pad)
        self.cand = nn.Conv2d(in_ch + hid_ch, hid_ch, kernel_size, padding=pad)
        self.norm = make_group_norm(hid_ch)

    def forward(self, x, h):
        xh = torch.cat([x, h], dim=1)
        r, z = torch.sigmoid(self.gates(xh)).chunk(2, dim=1)
        n = torch.tanh(self.norm(self.cand(torch.cat([x, r * h], dim=1))))
        return (1.0 - z) * n + z * h


class BiConvGRUEncoder(nn.Module):
    """Processes (B, NV, 4, 17, 13) sequentially forward & backward to capture mesoscale trajectories."""

    def __init__(self, hid_ch=32, nv=9, i0=4):
        super().__init__()
        self.nv = nv
        self.i0 = i0
        self.hid_ch = hid_ch
        self.fwd = ConvGRUCell(4, hid_ch)
        self.bwd = ConvGRUCell(4, hid_ch)
        self.proj = nn.Sequential(
            nn.Conv2d(2 * hid_ch, hid_ch, 1),
            make_group_norm(hid_ch),
            nn.SiLU(),
        )

    def forward(self, x_seq):
        B, T, _, H, W = x_seq.shape
        hf = torch.zeros(B, self.hid_ch, H, W, device=x_seq.device, dtype=x_seq.dtype)
        hb = torch.zeros(B, self.hid_ch, H, W, device=x_seq.device, dtype=x_seq.dtype)
        f_states, b_states = [], []
        for t in range(T):
            hf = self.fwd(x_seq[:, t], hf)
            f_states.append(hf)
        for t in range(T - 1, -1, -1):
            hb = self.bwd(x_seq[:, t], hb)
            b_states.append(hb)
        b_states = b_states[::-1]
        h_center = torch.cat([f_states[self.i0], b_states[self.i0]], dim=1)
        h_mean = torch.cat([torch.stack(f_states, dim=1).mean(dim=1), torch.stack(b_states, dim=1).mean(dim=1)], dim=1)
        return self.proj(0.5 * (h_center + h_mean))


class STConvGRUResUNet(nn.Module):
    def __init__(
        self,
        c_coarse,
        c_fine,
        c_static,
        syn_dim,
        grid,
        static_norm,
        nv=9,
        i0=4,
        width=40,
        coarse_w=56,
        gru_h=32,
        static_map_ch=8,
        drop_path=0.08,
        drop2d=0.12,
        dual_head=True,
    ):
        super().__init__()
        self.register_buffer('grid', torch.from_numpy(grid))
        self.register_buffer('static_norm', torch.from_numpy(static_norm).unsqueeze(0))
        self.register_buffer('s_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 1, 1, 4))
        self.nv = nv
        self.dual_head = dual_head

        cond_dim = 72
        self.cond_mlp = nn.Sequential(
            nn.Linear(32 + syn_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        self.bi_gru = BiConvGRUEncoder(hid_ch=gru_h, nv=nv, i0=i0)
        self.c_stem = nn.Sequential(
            nn.Conv2d(c_coarse + gru_h, coarse_w, 3, padding=1),
            make_group_norm(coarse_w),
            nn.SiLU(),
        )
        self.c_blk1 = FiLMResBlock(coarse_w, coarse_w, cond_dim, drop_path=0.0, drop2d=drop2d * 0.5)
        self.c_attn = SpatialSelfAttention(coarse_w, 17, 13, heads=4)
        self.c_blk2 = FiLMResBlock(coarse_w, coarse_w, cond_dim, drop_path=0.0, drop2d=drop2d * 0.5)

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
        self.e3_attn = SpatialSelfAttention(w3, 18, 10, heads=4)

        self.bot1 = FiLMResBlock(w3, w4, cond_dim, drop_path=drop_path, drop2d=drop2d)
        self.bot_attn = SpatialSelfAttention(w4, 9, 5, heads=4)
        self.bot2 = FiLMResBlock(w4, w4, cond_dim, drop_path=drop_path, drop2d=drop2d)

        self.u3 = FiLMResBlock(w4 + w3, w3, cond_dim, drop_path=drop_path * 0.5, drop2d=drop2d * 0.5)
        self.u2 = FiLMResBlock(w3 + w2, w2, cond_dim, drop_path=drop_path * 0.25, drop2d=drop2d * 0.5)
        self.u1 = FiLMResBlock(w2 + w1, w1, cond_dim, drop_path=0.0, drop2d=0.0)

        self.head_rt_rest = nn.Conv2d(w1, 2, 1)
        self.head_uv_rest = nn.Conv2d(w1, 2, 1)
        for m in (self.head_rt_rest, self.head_uv_rest):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        if dual_head:
            self.head_00 = nn.Conv2d(w1, 4, 1)
            nn.init.zeros_(self.head_00.weight)
            nn.init.zeros_(self.head_00.bias)

    def forward(self, x_coarse, x_fine, syn_vec, hours_utc, lead_00):
        B = x_coarse.shape[0]
        cond = self.cond_mlp(torch.cat([build_clock_features(hours_utc, lead_00), syn_vec], dim=1))
        x_seq = x_coarse[:, :self.nv * 4].reshape(B, self.nv, 4, 17, 13)
        gru_feat = self.bi_gru(x_seq)

        fc = self.c_stem(torch.cat([x_coarse, gru_feat], dim=1))
        fc = self.c_blk2(self.c_attn(self.c_blk1(fc, cond)), cond)
        fc_wrf = F.grid_sample(fc, self.grid.expand(B, -1, -1, -1), mode='bilinear', align_corners=True)

        x = torch.cat([
            fc_wrf,
            x_fine,
            self.static_norm.expand(B, -1, -1, -1),
            self.spatial_map.expand(B, -1, -1, -1),
        ], dim=1)
        x = F.pad(x, (2, 3, 1, 1), mode='replicate')

        e1 = self.e1(self.f_stem(x), cond)
        e2 = self.e2b(self.e2a(F.avg_pool2d(e1, 2), cond), cond)
        e3 = self.e3_attn(self.e3a(F.avg_pool2d(e2, 2), cond))
        b = self.bot2(self.bot_attn(self.bot1(F.avg_pool2d(e3, 2), cond)), cond)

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


def build_stconvgru(cfg, grid, static_norm):
    offs = list(cfg['offsets'])
    return STConvGRUResUNet(
        c_coarse=cfg['c_coarse'],
        c_fine=cfg['c_fine'],
        c_static=cfg['c_static'],
        syn_dim=cfg['syn_dim'],
        grid=grid,
        static_norm=static_norm,
        nv=len(offs),
        i0=offs.index(0),
        width=cfg.get('width', 40),
        coarse_w=cfg.get('coarse_w', 56),
        gru_h=cfg.get('gru_h', 32),
        static_map_ch=cfg.get('static_map_ch', 8),
        drop_path=cfg.get('drop_path', 0.08),
        drop2d=cfg.get('drop2d', 0.12),
        dual_head=cfg.get('dual_head', True),
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bloque', default='dev', choices=['dev', 'hold', 'full'])
    ap.add_argument('--seeds', default='0,1,2,3')
    ap.add_argument('--offsets', default='-6,-3,-2,-1,0,1,2,3,6')
    ap.add_argument('--causal', action='store_true')
    ap.add_argument('--feat_version', default='v6', choices=['v4', 'v6'])
    ap.add_argument('--iw_mode', default='synoptic', choices=['none', 'synoptic'])
    ap.add_argument('--only_03_21', action='store_true')
    ap.add_argument('--scored_boost', type=float, default=1.5)
    ap.add_argument('--width', type=int, default=40)
    ap.add_argument('--epochs', type=int, default=35)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    ap.add_argument('--name_prefix', default='stconvgru_v7')
    ap.add_argument('--save_oof', action='store_true')
    ap.add_argument('--save_ckpt', action='store_true')
    args = ap.parse_args()

    offs = tuple(int(x) for x in args.offsets.split(','))
    seeds = [int(s) for s in args.seeds.split(',')]
    iw = None if args.iw_mode == 'none' else args.iw_mode

    bundle = prepare_frame_split_data(
        split=args.bloque,
        offsets=offs,
        causal_mode=args.causal,
        base_mode='xi_hbias',
        feat_version=args.feat_version,
        iw_mode=iw,
        only_03_21=args.only_03_21,
        data_dir=os.path.join(RAIZ, 'data'),
    )
    model_cfg = dict(
        width=args.width,
        coarse_w=56,
        gru_h=32,
        static_map_ch=8,
        drop_path=0.08,
        drop2d=0.12,
        dual_head=not args.only_03_21,
    )
    for s in seeds:
        train_frame_model(
            model_builder=build_stconvgru,
            arch_name='STConvGRUResUNet',
            model_cfg=model_cfg,
            bundle=bundle,
            split=args.bloque,
            seed=s,
            offsets=offs,
            causal_mode=args.causal,
            base_mode='xi_hbias',
            loss_kind='metric',
            mse_mix=0.12,
            scored_boost=args.scored_boost,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            wd=5e-2,
            noise_std=0.06,
            ema_decay=0.99,
            name=f'{args.name_prefix}_{args.bloque}_s{s}',
            save_oof=args.save_oof,
            save_ckpt=args.save_ckpt,
            use_amp=True,
            notes=f'{args.name_prefix} fv={args.feat_version} iw={args.iw_mode} only0321={args.only_03_21}',
        )
