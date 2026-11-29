"""Family 4: SpectralUNO — U-shaped Fourier Neural Operator (2D Spectral Convolutions + FiLM
clock/synoptic conditioning). Learns global mesoscale mountain-wave & barrier-blocking
modes directly in 2D spatial frequency space alongside local terrain features.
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


class SpectralConv2d(nn.Module):
    """2D Fourier Spectral Convolution layer (safe fp32 FFT inside AMP)."""
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / max(in_channels * out_channels, 1) ** 0.5 * 0.25
        # Positive and negative y-frequency bands stored as real (..., 2) to stay weights_only & fp16-save friendly
        self.weights1 = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2, 2))
        self.weights2 = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2, 2))

    @staticmethod
    def _compl_mul2d(inp, weights_real_imag):
        w = torch.view_as_complex(weights_real_imag.float())
        return torch.einsum('bixy,ioxy->boxy', inp, w)

    def forward(self, x):
        orig_dtype = x.dtype
        B, _, H, W = x.shape
        x_fp32 = x.float()
        x_ft = torch.fft.rfft2(x_fp32, norm='ortho')

        m1 = min(self.modes1, H // 2)
        m2 = min(self.modes2, W // 2 + 1)
        out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :m1, :m2] = self._compl_mul2d(x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self._compl_mul2d(x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2])

        x_out = torch.fft.irfft2(out_ft, s=(H, W), norm='ortho')
        return x_out.to(orig_dtype)


class FiLMUNOBlock(nn.Module):
    """Fourier Spectral Conv + local 3x3 Conv + FiLM conditioning + residual MLP."""
    def __init__(self, cin, cout, cond_dim, modes1, modes2, drop_path=0.0):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.spec = SpectralConv2d(cout, cout, modes1, modes2)
        self.local = nn.Conv2d(cout, cout, 3, padding=1)
        self.norm1 = make_group_norm(cout)
        self.film = nn.Linear(cond_dim, 2 * cout)
        self.pw = nn.Conv2d(cout, cout, 1)
        self.norm2 = make_group_norm(cout)
        self.dp = DropPath(drop_path)

    def forward(self, x, cond):
        x0 = self.proj(x)
        h = self.norm1(self.spec(x0) + self.local(x0))
        g, b = self.film(cond).chunk(2, dim=-1)
        h = F.gelu(h * (1.0 + g.unsqueeze(-1).unsqueeze(-1)) + b.unsqueeze(-1).unsqueeze(-1))
        h = self.norm2(self.pw(h))
        return x0 + self.dp(F.gelu(h))


class SpectralUNO(nn.Module):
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

        # Coarse spectral encoder on 17x13 (low-mode synoptic only to prevent Fourier memorization)
        self.c_stem = nn.Sequential(nn.Conv2d(c_coarse, coarse_w, 3, padding=1), make_group_norm(coarse_w), nn.GELU())
        self.c_uno1 = FiLMUNOBlock(coarse_w, coarse_w, cond_dim, modes1=5, modes2=4)
        self.c_uno2 = FiLMUNOBlock(coarse_w, coarse_w, cond_dim, modes1=5, modes2=4)

        self.spatial_map = nn.Parameter(torch.zeros(1, static_map_ch, 70, 35))

        in_fine = coarse_w + c_fine + c_static + static_map_ch
        w1 = width
        w2 = ((int(width * 1.5) + 7) // 8) * 8
        w3 = width * 2
        w4 = width * 2

        self.drop2d = nn.Dropout2d(max(drop2d, 0.16))
        self.e1 = FiLMUNOBlock(in_fine, w1, cond_dim, modes1=10, modes2=6, drop_path=0.0)
        self.e2 = FiLMUNOBlock(w1, w2, cond_dim, modes1=8, modes2=5, drop_path=drop_path * 0.5)
        self.e3 = FiLMUNOBlock(w2, w3, cond_dim, modes1=6, modes2=4, drop_path=drop_path * 0.8)
        self.bot = FiLMUNOBlock(w3, w4, cond_dim, modes1=4, modes2=3, drop_path=drop_path)

        self.u3 = FiLMUNOBlock(w4 + w3, w3, cond_dim, modes1=6, modes2=4, drop_path=drop_path * 0.5)
        self.u2 = FiLMUNOBlock(w3 + w2, w2, cond_dim, modes1=8, modes2=5, drop_path=drop_path * 0.25)
        self.u1 = FiLMUNOBlock(w2 + w1, w1, cond_dim, modes1=10, modes2=6, drop_path=0.0)
        self.ref = nn.Sequential(nn.Conv2d(w1, w1, 3, padding=1), make_group_norm(w1), nn.GELU())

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

        fc = self.c_uno2(self.c_uno1(self.c_stem(x_coarse), cond), cond)
        fc_wrf = F.grid_sample(fc, self.grid.expand(B, -1, -1, -1), mode='bilinear', align_corners=True)

        x = torch.cat([
            fc_wrf,
            x_fine,
            self.static_norm.expand(B, -1, -1, -1),
            self.spatial_map.expand(B, -1, -1, -1),
        ], dim=1)
        x = F.pad(x, (2, 3, 1, 1), mode='replicate')  # 72x40

        e1 = self.e1(x, cond)
        e2 = self.drop2d(self.e2(F.avg_pool2d(e1, 2), cond))
        e3 = self.drop2d(self.e3(F.avg_pool2d(e2, 2), cond))
        b = self.drop2d(self.bot(F.avg_pool2d(e3, 2), cond))

        d3 = self.u3(torch.cat([F.interpolate(b, size=e3.shape[2:], mode='bilinear', align_corners=False), e3], dim=1), cond)
        d2 = self.u2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False), e2], dim=1), cond)
        d1 = self.u1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False), e1], dim=1), cond)
        feat = self.ref(d1)[:, :, 1:-1, 2:-3]

        out_rest = self.head_rest(feat)
        if self.dual_head:
            out_00 = self.head_00(feat)
            is00 = (hours_utc == 0).to(feat.dtype).view(B, 1, 1, 1)
            out = is00 * out_00 + (1.0 - is00) * out_rest
        else:
            out = out_rest
        return out.permute(0, 2, 3, 1) * self.s_scale


def build_spectral_uno(cfg, grid, static_norm):
    return SpectralUNO(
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
        use_syn_cond=cfg.get('use_syn_cond', False),
        dual_head=cfg.get('dual_head', True),
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nombre', default='spectral_uno')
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
        data_dir=os.path.join(RAIZ, 'data'),
    )
    model_cfg = dict(
        width=args.width,
        coarse_w=args.coarse_w,
        static_map_ch=8,
        drop_path=args.drop_path,
        drop2d=args.drop2d,
        use_syn_cond=False,
        dual_head=not args.no_dual_head,
    )
    notes = f'SpectralUNO base={args.base_mode},loss={args.loss_kind},mix={args.mse_mix},win={offs},w={args.width},ep={args.epochs}'
    train_frame_model(
        build_spectral_uno,
        'SpectralUNO',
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
