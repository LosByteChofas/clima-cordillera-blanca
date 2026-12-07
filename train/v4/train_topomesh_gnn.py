"""Architecture: TopoMeshGNN — Multi-Scale Directed Terrain-Advection Graph Neural Network.

Genuinely orthogonal to 2D CNNs/U-Nets:
- Treats the 70x35 (2,450-node) Andean grid as a multi-scale directed graph with edges at
  radii r = 1, 2, 4, 8 cells (~3 km to ~24 km).
- Every directed edge (j -> i) carries BOTH static terrain geometry (dx, dy, dist, dz, slope)
  AND dynamic upwind advection features (wind_dot_edge, wind_cross_edge, upwind_dT, upwind_dq).
- Message passing uses edge-conditioned anisotropic gated aggregation (GraphCast/MeshGraphNet
  inspired, vectorized on the regular mesh for full Tensor-Core GPU speed with zero PyG deps).
- Includes Coarse 17x13 GFS attention encoder, FiLM UTC-clock modulation, and split
  Thermodynamics (optionally differentiable Td->RH Magnus-Tetens) vs Wind (U, V) heads.
"""
import argparse
import math
import os
import sys
import numpy as np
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
from train.v4.train_wind_flow_v6 import WindPhysicsLoss

# 24 multi-scale directed neighbor offsets (dr, dc): 8@r1, 8@r2, 4@r4, 4@r8
# (dr > 0 means source j is North of target i; dc > 0 means source j is East of target i)
MESH_OFFSETS = (
    # Local 3 km (8-connected)
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
    # Mid-valley 6 km (8-connected)
    (-2, 0), (2, 0), (0, -2), (0, 2),
    (-2, -2), (-2, 2), (2, -2), (2, 2),
    # Ridge-valley 12 km (4 cardinal + 4 diag -> keep 4 cardinal + 4 diag? 4 cardinal + 4 diag at r=4,8 = 24 total)
    (-4, 0), (4, 0), (0, -4), (0, 4),
    # Cordillera-scale 24 km
    (-8, 0), (8, 0), (0, -8), (0, 8),
)


def _shift_2d(x, dr, dc):
    """Gather neighbor at (r + dr, c + dc) for (B, C, H, W) using replicate boundary padding."""
    H, W = x.shape[-2], x.shape[-1]
    pr, pc = abs(dr), abs(dc)
    if pr == 0 and pc == 0:
        return x
    xp = F.pad(x, (pc, pc, pr, pr), mode='replicate')
    r0 = pr + dr
    c0 = pc + dc
    return xp[..., r0:r0 + H, c0:c0 + W]


def _build_static_edge_tensors(dem_norm, dz_scale=1.0):
    """Precompute static edge geometry (K, 5, H, W) for all K directed mesh offsets."""
    # dem_norm is normalized DEM (H, W) from static_norm[0]
    H, W = dem_norm.shape
    dem_t = torch.as_tensor(dem_norm, dtype=torch.float32).view(1, 1, H, W)
    edges = []
    for dr, dc in MESH_OFFSETS:
        # Direction vector from source j=(r+dr, c+dc) TO target i=(r, c) is (-dc, -dr)
        # Remember row increases Northward (+y), col increases Eastward (+x)
        dist = math.hypot(dr, dc)
        ux = -dc / dist  # unit vector East from j -> i
        uy = -dr / dist  # unit vector North from j -> i
        z_j = _shift_2d(dem_t, dr, dc)
        dz = (dem_t - z_j) * dz_scale  # elevation gain going j -> i (positive = uphill)
        slope = dz / dist
        ex = torch.full((1, 1, H, W), ux, dtype=torch.float32)
        ey = torch.full((1, 1, H, W), uy, dtype=torch.float32)
        ed = torch.full((1, 1, H, W), math.log(1.0 + dist) / math.log(9.0), dtype=torch.float32)
        edges.append(torch.cat([ex, ey, ed, dz, slope], dim=1))  # (1, 5, H, W)
    return torch.cat(edges, dim=0)  # (K, 5, H, W)


class EdgeConditionedMPBlock(nn.Module):
    """Vectorized Edge-Conditioned Anisotropic Message Passing Block on the 70x35 terrain mesh.

    For each directed edge j -> i:
      msg_{j->i} = SiLU(W_src(h_j) + W_dst(h_i) + e_emb_{j->i})
      gate_{j->i} = sigmoid(W_gate(msg_{j->i}))
      agg_i = sum_j (gate_{j->i} * msg_{j->i}) / (sum_j gate_{j->i} + eps)
    """
    def __init__(self, dim, edge_dim, cond_dim, offsets=MESH_OFFSETS, drop_path=0.08, drop2d=0.08):
        super().__init__()
        self.offsets = offsets
        self.norm1 = make_group_norm(dim)
        self.w_src = nn.Conv2d(dim, dim, 1, bias=False)
        self.w_dst = nn.Conv2d(dim, dim, 1, bias=False)
        self.w_edge = nn.Conv2d(edge_dim, dim, 1, bias=True)
        self.w_gate = nn.Conv2d(dim, dim, 1, bias=True)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.film = nn.Linear(cond_dim, 2 * dim)
        self.drop = nn.Dropout2d(drop2d) if drop2d > 0 else nn.Identity()
        self.dp = DropPath(drop_path)

        # Node FFN (2-layer inverted bottleneck)
        self.norm2 = make_group_norm(dim)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 1),
            nn.GELU(),
            nn.Dropout2d(drop2d) if drop2d > 0 else nn.Identity(),
            nn.Conv2d(dim * 2, dim, 1),
        )

    def forward(self, h, edge_feats, cond):
        # h: (B, C, H, W), edge_feats: (B, K, E_dim, H, W)
        B, C, H, W = h.shape
        K, E_dim = edge_feats.shape[1], edge_feats.shape[2]
        x = self.norm1(h)
        h_src = self.w_src(x)
        h_dst = self.w_dst(x).unsqueeze(1)  # (B, 1, C, H, W)
        e_proj = self.w_edge(edge_feats.reshape(B * K, E_dim, H, W)).reshape(B, K, C, H, W)

        num = torch.zeros((B, C, H, W), device=h.device, dtype=h.dtype)
        den = torch.full((B, C, H, W), 1e-4, device=h.device, dtype=h.dtype)

        chunk = 8
        for k0 in range(0, K, chunk):
            k1 = min(k0 + chunk, K)
            kc = k1 - k0
            nbrs = torch.stack([_shift_2d(h_src, dr, dc) for dr, dc in self.offsets[k0:k1]], dim=1)
            m = F.silu(nbrs + h_dst + e_proj[:, k0:k1])
            g = torch.sigmoid(self.w_gate(m.reshape(B * kc, C, H, W)).reshape(B, kc, C, H, W))
            num = num + (g * m).sum(dim=1)
            den = den + g.sum(dim=1)

        agg = self.proj(num / den)
        gb = self.film(cond).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        agg = agg * (1.0 + gamma) + beta
        h = h + self.dp(self.drop(agg))
        h = h + self.dp(self.ffn(self.norm2(h)))
        return h


class TopoMeshGNN(nn.Module):
    """Multi-Scale Directed Terrain-Advection Graph Neural Network for 3 km Andean Downscaling."""
    def __init__(self, cfg, grid, static_norm):
        super().__init__()
        dim = int(cfg.get('width', 56))
        cw = int(cfg.get('coarse_w', 48))
        edge_dim = int(cfg.get('edge_dim', 24))
        n_layers = int(cfg.get('n_layers', 5))
        sm_ch = int(cfg.get('static_map_ch', 8))
        dp = float(cfg.get('drop_path', 0.08))
        d2 = float(cfg.get('drop2d', 0.10))
        self.dual_head = bool(cfg.get('dual_head', True))

        self.register_buffer('grid', torch.as_tensor(grid, dtype=torch.float32))
        self.register_buffer('static_norm', torch.as_tensor(static_norm, dtype=torch.float32).unsqueeze(0))
        self.register_buffer('out_scale', torch.tensor(S_SCALE, dtype=torch.float32).view(1, 4, 1, 1))
        self.register_buffer('static_edges', _build_static_edge_tensors(static_norm[0]))  # (K, 5, 70, 35)

        self.spatial_map = nn.Parameter(torch.zeros(1, sm_ch, 70, 35))
        nn.init.trunc_normal_(self.spatial_map, std=0.02)

        cond_dim = 64
        self.cond_mlp = nn.Sequential(
            nn.Linear(32, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # Coarse 17x13 synoptic encoder + global attention
        self.c_enc = nn.Sequential(
            nn.Conv2d(cfg['c_coarse'], cw, 3, padding=1, bias=False),
            make_group_norm(cw),
            nn.GELU(),
            nn.Conv2d(cw, cw, 3, padding=1, bias=False),
            make_group_norm(cw),
            nn.GELU(),
        )
        self.c_attn = SpatialSelfAttention(cw, 17, 13, heads=4)

        # Shared edge encoder: 5 static + 4 dynamic advection features = 9 -> edge_dim
        self.edge_enc = nn.Sequential(
            nn.Conv2d(9, edge_dim, 1, bias=False),
            make_group_norm(edge_dim),
            nn.SiLU(),
            nn.Conv2d(edge_dim, edge_dim, 1),
        )

        # Node stem on 70x35 (2,450 nodes)
        in_node = cw + cfg['c_fine'] + cfg['c_static'] + sm_ch
        self.node_stem = nn.Sequential(
            nn.Conv2d(in_node, dim, 1, bias=False),
            make_group_norm(dim),
            nn.GELU(),
        )

        # Multi-scale message passing layers + global bottleneck attention in the middle
        self.mp_blocks = nn.ModuleList([
            EdgeConditionedMPBlock(
                dim=dim,
                edge_dim=edge_dim,
                cond_dim=cond_dim,
                offsets=MESH_OFFSETS,
                drop_path=dp * (i + 1) / max(n_layers, 1),
                drop2d=d2,
            )
            for i in range(n_layers)
        ])
        self.mid_idx = n_layers // 2
        self.global_attn = SpatialSelfAttention(dim, 18, 9, heads=4)
        self.global_fuse = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            make_group_norm(dim),
            nn.GELU(),
        )

        # Split Thermo (RH, T) and Wind (U, V) decoders
        def _head(out_c):
            return nn.Sequential(
                nn.Conv2d(dim, dim, 1, bias=False),
                make_group_norm(dim),
                nn.GELU(),
                nn.Conv2d(dim, out_c, 1),
            )

        self.head_th_rest = _head(2)
        self.head_uv_rest = _head(2)
        for h in (self.head_th_rest, self.head_uv_rest):
            nn.init.zeros_(h[-1].weight)
            nn.init.zeros_(h[-1].bias)
        if self.dual_head:
            self.head_00 = _head(4)
            nn.init.zeros_(self.head_00[-1].weight)
            nn.init.zeros_(self.head_00[-1].bias)

    def _compute_edge_embeddings(self, x_fine):
        """Build K edge embeddings (B, K, edge_dim, 70, 35) combining terrain geometry & GFS upwind advection."""
        B, _, H, W = x_fine.shape
        rh = x_fine[:, 0:1]
        tk = x_fine[:, 1:2]
        u = x_fine[:, 2:3]
        v = x_fine[:, 3:4]

        raw_list = []
        for k, (dr, dc) in enumerate(MESH_OFFSETS):
            st_e = self.static_edges[k:k + 1].expand(B, -1, -1, -1)
            ux = st_e[:, 0:1]
            uy = st_e[:, 1:2]
            u_j = _shift_2d(u, dr, dc)
            v_j = _shift_2d(v, dr, dc)
            t_j = _shift_2d(tk, dr, dc)
            rh_j = _shift_2d(rh, dr, dc)

            u_along = u_j * ux + v_j * uy
            u_cross = -u_j * uy + v_j * ux
            up_gate = F.relu(u_along)
            dt_adv = (t_j - tk) * up_gate
            drh_adv = (rh_j - rh) * up_gate
            raw_list.append(torch.cat([st_e, u_along, u_cross, dt_adv, drh_adv], dim=1))

        K = len(MESH_OFFSETS)
        raw_all = torch.stack(raw_list, dim=1)  # (B, K, 9, H, W)
        emb = self.edge_enc(raw_all.reshape(B * K, 9, H, W)).reshape(B, K, -1, H, W)
        return emb

    def forward(self, x_coarse, x_fine, syn_vec, hours_utc, lead_00):
        B = x_coarse.shape[0]
        cond = self.cond_mlp(build_clock_features(hours_utc, lead_00))

        hc = self.c_attn(self.c_enc(x_coarse))
        hc_up = F.grid_sample(hc, self.grid.expand(B, -1, -1, -1), mode='bilinear', padding_mode='border', align_corners=True)

        node_in = torch.cat([
            hc_up,
            x_fine,
            self.static_norm.expand(B, -1, -1, -1),
            self.spatial_map.expand(B, -1, -1, -1),
        ], dim=1)
        h = self.node_stem(node_in)

        edge_embs = self._compute_edge_embeddings(x_fine)

        for idx, blk in enumerate(self.mp_blocks):
            h = blk(h, edge_embs, cond)
            if idx == self.mid_idx:
                # Global domain-wide context via pooled attention (18x9)
                g_in = F.adaptive_avg_pool2d(h, (18, 9))
                g_out = F.interpolate(self.global_attn(g_in), size=(70, 35), mode='bilinear', align_corners=False)
                h = self.global_fuse(torch.cat([h, g_out], dim=1))

        out_rest = torch.cat([self.head_th_rest(h), self.head_uv_rest(h)], dim=1)
        if self.dual_head:
            out_00 = self.head_00(h)
            is00 = (hours_utc == 0).view(B, 1, 1, 1)
            out = torch.where(is00, out_00, out_rest)
        else:
            out = out_rest
        return (out * self.out_scale).permute(0, 2, 3, 1).contiguous()


def build_topomesh_gnn(cfg, grid, static_norm):
    return TopoMeshGNN(cfg, grid, static_norm)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bloque', default='dev', choices=['dev', 'hold', 'full'])
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--feat_version', default='v8', choices=['v4', 'v6', 'v8', 'v8_cross'])
    ap.add_argument('--width', type=int, default=48)
    ap.add_argument('--n_layers', type=int, default=5)
    ap.add_argument('--edge_dim', type=int, default=24)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    ap.add_argument('--wd', type=float, default=8e-2)
    ap.add_argument('--noise_std', type=float, default=0.09)
    ap.add_argument('--use_wind_loss', action='store_true')
    ap.add_argument('--name', default='topomesh_v8')
    ap.add_argument('--save_oof', action='store_true')
    ap.add_argument('--save_ckpt', action='store_true')
    args = ap.parse_args()

    bundle = prepare_frame_split_data(
        split=args.bloque,
        offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
        causal_mode=False,
        base_mode='xi',
        compact_feats=True,
        feat_version=args.feat_version,
        recency_half_life=None,
        data_dir=os.path.join(RAIZ, 'data'),
    )
    mcfg = dict(
        width=args.width,
        coarse_w=48,
        edge_dim=args.edge_dim,
        n_layers=args.n_layers,
        static_map_ch=8,
        drop_path=0.08,
        drop2d=0.10,
        dual_head=True,
    )
    crit = WindPhysicsLoss(var_weights=(0.25, 0.25, 0.25, 0.25), grad_w=0.04, spd_w=0.05) if args.use_wind_loss else None
    for s in [int(x) for x in args.seeds.split(',') if x.strip()]:
        train_frame_model(
            model_builder=build_topomesh_gnn,
            arch_name='TopoMeshGNN',
            model_cfg=mcfg,
            bundle=bundle,
            split=args.bloque,
            seed=s,
            base_mode='xi',
            loss_kind='metric',
            mse_mix=0.0,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            wd=args.wd,
            noise_std=args.noise_std,
            name=args.name,
            save_oof=args.save_oof,
            save_ckpt=args.save_ckpt,
            use_amp=True,
            custom_crit=crit,
            notes=f'TopoMeshGNN fv={args.feat_version} w={args.width} L={args.n_layers} wl={args.use_wind_loss}',
        )
