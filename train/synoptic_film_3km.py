"""SynopticFiLMNet: Dual-Scale Synoptic (17x13) + Orographic (70x35) Network with FiLM Hour Conditioning.

CS & Atmospheric Physics Design:
1. Synoptic Branch (full 17x13 GFS = 444x330 km): 3D spatio-temporal conv + FiLM ResBlocks +
   Global Self-Attention over all 221 synoptic nodes BEFORE cropping/sampling to 70x35.
   Captures Pacific sea-breezes & Amazonian moisture surges approaching the Cordillera Blanca.
2. High-Res Orographic Branch (70x35): Dilated ResBlocks + Global Spatial Attention +
   orographic forcing (v . grad(DEM)), spatial gradients, temporal tendencies, and dewpoint proxy.
3. FiLM Conditioning (gamma(h), beta(h)) per UTC hour: cleanly separates 00Z (initial analysis)
   from 03-21Z (mesoscale boundary-layer drift & mountain-valley winds).
4. Direct Physical GFS Residual + Gaussian Input Jitter + Recency Weighting + EMA.
"""
import argparse, copy, json, math, os, time
from datetime import datetime, timedelta
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
DATOS = os.path.join(RAIZ, 'data') + '/'
REF = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float32)
NOM = ('RH', 'T', 'U', 'V')
OFFS = [-2, -1, 0]
I0 = OFFS.index(0)


def load_data():
    with np.load(DATOS + 'static.npz') as f:
        st = {k: f[k] for k in ('dem', 'gfs_lats', 'gfs_lons', 'wrf_lats', 'wrf_lons')}
    with np.load(DATOS + 'train.npz') as f:
        X, Y, times = f['X'].astype(np.float32), f['Y'].astype(np.float32), f['times'].astype(str)
    return st, X, Y, times


def ventanas(ts, offs=OFFS, limite=None):
    hs = [datetime.strptime(str(t), '%Y%m%d%H') for t in ts]
    pos = {t: i for i, t in enumerate(hs)}
    lim = None if limite is None else datetime.strptime(limite, '%Y%m%d%H')
    ind = np.zeros((len(hs), len(offs)), np.int64)
    falta = np.zeros(len(hs), np.int64)
    for i, t in enumerate(hs):
        disp = {
            o: pos[t + timedelta(hours=o)]
            for o in offs
            if (t + timedelta(hours=o)) in pos and (lim is None or t + timedelta(hours=o) < lim)
        }
        for j, o in enumerate(offs):
            if o in disp:
                ind[i, j] = disp[o]
            else:
                ind[i, j] = disp[min(disp, key=lambda q: (abs(q - o), abs(q), q))] if disp else i
                falta[i] += 1
    return ind, np.array([t.hour for t in hs], dtype=np.int64), falta


def build_static_tensors(st):
    lat, lon = np.meshgrid(st['wrf_lats'], st['wrf_lons'], indexing='ij')
    nc = lambda c, e: (c - e[0]) / (e[-1] - e[0]) * 2 - 1
    grid = np.stack([nc(lon, st['gfs_lons']), nc(lat, st['gfs_lats'])], -1)

    dem = np.asarray(st['dem'], np.float64)
    R = 6371000.0
    phi = np.deg2rad(st['wrf_lats'].astype(np.float64))
    lam = np.deg2rad(st['wrf_lons'].astype(np.float64))
    dz_dx = np.gradient(dem, lam, axis=1) / (R * np.cos(phi)[:, None])
    dz_dy = np.gradient(dem, phi, axis=0) / R
    curv = np.gradient(dz_dx, lam, axis=1) / (R * np.cos(phi)[:, None]) + np.gradient(dz_dy, phi, axis=0) / R

    norm_s = lambda a: a / max(a.std(), 1e-6)
    topo = np.stack([
        (dem - dem.mean()) / max(dem.std(), 1e-6),
        norm_s(dz_dx),
        norm_s(dz_dy),
        norm_s(curv),
        nc(lat, (lat.min(), lat.max())),
        nc(lon, (lon.min(), lon.max())),
    ], axis=0)
    slopes = np.stack([norm_s(dz_dx), norm_s(dz_dy)], axis=0)
    return (
        torch.tensor(grid[None], dtype=torch.float32),
        torch.tensor(topo[None], dtype=torch.float32),
        torch.tensor(slopes[None], dtype=torch.float32),
    )


class FiLMResBlock(nn.Module):
    """Residual block modulated by UTC hour embedding via Feature-wise Linear Modulation."""
    def __init__(self, dim, h_dim, dilation=1, drop=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, dim)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, dim)
        self.film = nn.Linear(h_dim, dim * 2)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x, h_emb):
        gb = self.film(h_emb)[:, :, None, None]
        gamma, beta = gb.chunk(2, dim=1)
        h = self.norm1(self.conv1(x))
        h = F.gelu(h * (1.0 + gamma) + beta)
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return F.gelu(x + h)


class SynopticEncoder(nn.Module):
    """Encodes the full 17x13 GFS domain (444x330 km) with 3D temporal conv + Global Attention."""
    def __init__(self, syn_dim=64, h_dim=64, drop=0.1):
        super().__init__()
        self.tc = nn.Sequential(
            nn.Conv3d(4, 16, kernel_size=(3, 3, 3), padding=(0, 1, 1)),
            nn.GELU(),
        )
        # 12 (raw seq) + 8 (dt1, dt2) + 16 (3D conv) + 4 (clock) = 40
        self.stem = nn.Sequential(
            nn.Conv2d(40, syn_dim, 3, padding=1),
            nn.GroupNorm(8, syn_dim),
            nn.GELU(),
        )
        self.rb1 = FiLMResBlock(syn_dim, h_dim, dilation=1, drop=drop)
        self.rb2 = FiLMResBlock(syn_dim, h_dim, dilation=2, drop=drop)
        self.pos = nn.Parameter(torch.randn(1, 17 * 13, syn_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=syn_dim, nhead=4, dim_feedforward=syn_dim * 2,
            dropout=drop, activation='gelu', batch_first=True, norm_first=True
        )
        self.attn = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, x_norm, reloj_17x13, h_emb):
        # x_norm: (B, 3, 17, 13, 4)
        B = x_norm.shape[0]
        seq = x_norm.permute(0, 1, 4, 2, 3).flatten(1, 2)  # (B, 12, 17, 13)
        dt1 = seq[:, 8:12] - seq[:, 4:8]
        dt2 = seq[:, 8:12] - seq[:, 0:4]
        tc_feat = self.tc(x_norm.permute(0, 4, 1, 2, 3)).squeeze(2)  # (B, 16, 17, 13)
        z = self.stem(torch.cat([seq, dt1, dt2, tc_feat, reloj_17x13], dim=1))
        z = self.rb1(z, h_emb)
        z = self.rb2(z, h_emb)

        tokens = z.flatten(2).transpose(1, 2) + self.pos  # (B, 221, C)
        tokens = self.attn(tokens)
        z_attn = tokens.transpose(1, 2).reshape(B, -1, 17, 13)
        return z + z_attn


class GlobalSpatialAttention(nn.Module):
    def __init__(self, dim, heads=4, drop=0.1):
        super().__init__()
        self.down = nn.AvgPool2d(2)
        self.pos = nn.Parameter(torch.randn(1, 35 * 17, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 2,
            dropout=drop, activation='gelu', batch_first=True, norm_first=True
        )
        self.attn = nn.TransformerEncoder(layer, num_layers=2)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        t = self.down(x)
        ht, wt = t.shape[2], t.shape[3]
        tokens = t.flatten(2).transpose(1, 2) + self.pos[:, :ht * wt, :]
        tokens = self.attn(tokens)
        out = tokens.transpose(1, 2).reshape(B, C, ht, wt)
        out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=True)
        return x + self.proj(out)


class SynopticFiLMNet(nn.Module):
    def __init__(self, grid, topo, slopes, width=96, syn_dim=64, h_dim=64, drop=0.12):
        super().__init__()
        self.register_buffer('grid', grid)
        self.register_buffer('topo', topo)
        self.register_buffer('slopes', slopes)
        self.register_buffer('mu_x', torch.zeros(1, 1, 1, 4))
        self.register_buffer('sd_x', torch.ones(1, 1, 1, 4))
        self.register_buffer('res_scale', torch.tensor([10.0, 2.0, 2.0, 2.0]).view(1, 4, 1, 1))

        self.hour_emb = nn.Embedding(24, h_dim)
        self.synoptic = SynopticEncoder(syn_dim=syn_dim, h_dim=h_dim, drop=drop)

        # High-res input: 12 (gfs_seq) + 8 (dt1,dt2) + 8 (grad_x,grad_y) + 4 (oro/wspd/dew) + 6 (topo) + syn_dim
        in_hi = 38 + syn_dim
        self.stem_hi = nn.Sequential(
            nn.Conv2d(in_hi, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.b1 = FiLMResBlock(width, h_dim, dilation=1, drop=drop)
        self.b2 = FiLMResBlock(width, h_dim, dilation=2, drop=drop)
        self.b3 = FiLMResBlock(width, h_dim, dilation=4, drop=drop)
        self.attn_hi = GlobalSpatialAttention(width, heads=4, drop=drop)
        self.b4 = FiLMResBlock(width, h_dim, dilation=1, drop=drop)

        self.head_thermo = nn.Sequential(
            nn.Conv2d(width + 6, width // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width // 2, 2, 1),
        )
        self.head_wind = nn.Sequential(
            nn.Conv2d(width + 6, width // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width // 2, 2, 1),
        )
        # Hour-specific bias/gain calibration for 00Z vs 03-21Z regime shift
        self.hour_bias = nn.Parameter(torch.zeros(24, 4, 1, 1))

    def forward(self, x_raw, h):
        B = x_raw.shape[0]
        x_norm = (x_raw - self.mu_x) / self.sd_x.clamp_min(1e-6)
        h_emb = self.hour_emb(h.long())

        ang = 2 * math.pi * h.float() / 24.0
        reloj = torch.stack([
            torch.sin(ang), torch.cos(ang),
            torch.sin(2 * ang), torch.cos(2 * ang)
        ], 1)[:, :, None, None]

        # 1. Synoptic full-domain encoding (17x13 -> 70x35)
        syn_17x13 = self.synoptic(x_norm, reloj.expand(B, 4, 17, 13), h_emb)
        grid_b = self.grid.expand(B, -1, -1, -1)
        syn_hi = F.grid_sample(syn_17x13, grid_b, align_corners=True)

        # 2. High-res GFS interpolation & physics features
        gfs_t_hi_raw = F.grid_sample(x_raw[:, I0].permute(0, 3, 1, 2), grid_b, align_corners=True)
        gfs_seq_hi = F.grid_sample(x_norm.permute(0, 1, 4, 2, 3).flatten(1, 2), grid_b, align_corners=True)

        dt1 = gfs_seq_hi[:, 8:12] - gfs_seq_hi[:, 4:8]
        dt2 = gfs_seq_hi[:, 8:12] - gfs_seq_hi[:, 0:4]
        gx = gfs_seq_hi[:, 8:12]
        grad_x = F.pad(gx[:, :, :, 1:] - gx[:, :, :, :-1], (0, 1, 0, 0))
        grad_y = F.pad(gx[:, :, 1:, :] - gx[:, :, :-1, :], (0, 0, 0, 1))

        u_hi, v_hi = gx[:, 2:3], gx[:, 3:4]
        sx, sy = self.slopes[:, 0:1].expand(B, -1, -1, -1), self.slopes[:, 1:2].expand(B, -1, -1, -1)
        oro_up = u_hi * sx + v_hi * sy
        oro_cr = u_hi * sy - v_hi * sx
        wspd = torch.sqrt(u_hi ** 2 + v_hi ** 2 + 1e-6)
        dew_proxy = (100.0 - gfs_t_hi_raw[:, 0:1]) * ((gfs_t_hi_raw[:, 1:2] - 273.15) / 50.0) / 20.0

        topo_b = self.topo.expand(B, -1, -1, -1)
        feat = torch.cat([
            gfs_seq_hi, dt1, dt2, grad_x, grad_y,
            oro_up, oro_cr, wspd, dew_proxy,
            topo_b, syn_hi
        ], dim=1)

        z = self.stem_hi(feat)
        z = self.b1(z, h_emb)
        z = self.b2(z, h_emb)
        z = self.b3(z, h_emb)
        z = self.attn_hi(z)
        z = self.b4(z, h_emb)

        zt = torch.cat([z, topo_b], dim=1)
        delta = torch.cat([self.head_thermo(zt), self.head_wind(zt)], dim=1) * self.res_scale
        delta = delta + self.hour_bias[h.long()]
        return (gfs_t_hi_raw + delta).permute(0, 2, 3, 1)


class WeightedMetricLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('ref', torch.tensor(REF, dtype=torch.float32).view(1, 1, 1, 4))

    def forward(self, pred, target, sample_w=None):
        err2 = (pred - target) ** 2
        if sample_w is not None:
            w = sample_w.view(-1, 1, 1, 1)
            mse = (err2 * w).mean(dim=(0, 1, 2), keepdim=True) / w.mean()
        else:
            mse = err2.mean(dim=(0, 1, 2), keepdim=True)
        rmse = torch.sqrt(mse + 1e-6)
        return (rmse / self.ref).mean()


def train_model(X, Y, times, horas, indices_tr, ids, st, semilla, epocas=32, lr=1.2e-3, lote=32, width=96, syn_dim=64, drop=0.12, half_life=60.0, jitter=0.05):
    torch.manual_seed(semilla)
    np.random.seed(semilla)
    grid, topo, slopes = build_static_tensors(st)
    net = SynopticFiLMNet(grid, topo, slopes, width=width, syn_dim=syn_dim, drop=drop).to(dev)

    Xs = X[ids]
    mu_x = torch.tensor(Xs.mean((0, 1, 2)), dtype=torch.float32, device=dev).view(1, 1, 1, 4)
    sd_x = torch.tensor(Xs.std((0, 1, 2)), dtype=torch.float32, device=dev).view(1, 1, 1, 4)
    net.mu_x.copy_(mu_x)
    net.sd_x.copy_(sd_x)

    t_dates = [datetime.strptime(str(t), '%Y%m%d%H') for t in times]
    t_end = max(t_dates[i] for i in ids)
    ages = np.array([(t_end - t_dates[i]).total_seconds() / 86400.0 for i in range(len(times))], dtype=np.float32)
    weights = 0.5 ** (ages / half_life) if half_life > 0 else np.ones(len(times), dtype=np.float32)
    weights = weights / weights[ids].mean()

    loss_fn = WeightedMetricLoss().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    steps = epocas * math.ceil(len(ids) / lote)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    ema = copy.deepcopy(net)
    for p in ema.parameters():
        p.requires_grad_(False)
    ema_decay = 0.995

    orden = ids.copy()
    t0 = time.time()
    for ep in range(epocas):
        net.train()
        np.random.shuffle(orden)
        for i in range(0, len(orden), lote):
            b = orden[i:i + lote]
            xb = torch.as_tensor(X[indices_tr[b]], device=dev)
            if jitter > 0:
                xb = xb + jitter * sd_x * torch.randn_like(xb)
            hb = torch.as_tensor(horas[b], dtype=torch.long, device=dev)
            yb = torch.as_tensor(Y[b], device=dev)
            wb = torch.as_tensor(weights[b], device=dev) * torch.where(hb % 3 == 0, 1.2, 0.9)

            pr = net(xb, hb)
            loss = loss_fn(pr, yb, wb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()

            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), net.parameters()):
                    pe.mul_(ema_decay).add_(pn, alpha=1.0 - ema_decay)

        if (ep + 1) % 8 == 0 or ep == 0 or ep + 1 == epocas:
            print(f'SynopticFiLM s{semilla} ep {ep + 1}/{epocas} ({time.time() - t0:.1f}s)', flush=True)
    return ema


@torch.inference_mode()
def infer(net, X, horas, ind_map, ids_blk):
    net.eval()
    out = []
    for i in range(0, len(ids_blk), 64):
        b = ids_blk[i:i + 64]
        xb = torch.as_tensor(X[ind_map[b]], device=dev)
        hb = torch.as_tensor(horas[b], dtype=torch.long, device=dev)
        out.append(net(xb, hb).cpu().numpy())
    return np.concatenate(out)


def eval_score(pred, Y, horas, ids_blk, lo, hi):
    P = np.clip(pred, lo, hi)
    m = horas[ids_blk] % 3 == 0
    err = P[m].astype(np.float64) - Y[ids_blk[m]]
    rmse = np.sqrt((err ** 2).mean((0, 1, 2)))
    return dict(score=float(1 - (rmse / REF).mean()), **{n: float(r) for n, r in zip(NOM, rmse)})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bloque', choices=['dev', 'hold', 'final'], required=True)
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--epocas', type=int, default=32)
    ap.add_argument('--width', type=int, default=96)
    ap.add_argument('--syn_dim', type=int, default=64)
    ap.add_argument('--half_life', type=float, default=60.0)
    ap.add_argument('--jitter', type=float, default=0.05)
    ap.add_argument('--salida', default=None)
    a = ap.parse_args()

    OUT = a.salida or os.path.join(RAIZ, 'experimentos', 'out')
    os.makedirs(OUT, exist_ok=True)
    st, X, Y, times = load_data()
    indices_all, horas, _ = ventanas(times)

    if a.bloque == 'final':
        ids = np.arange(len(times))
        lo, hi = Y.min((0, 1, 2)), Y.max((0, 1, 2))
        net = train_model(X, Y, times, horas, indices_all, ids, st, a.semilla, epocas=a.epocas, width=a.width, syn_dim=a.syn_dim, half_life=a.half_life, jitter=a.jitter)
        torch.save({
            'estado': {k: v.cpu() for k, v in net.state_dict().items()},
            'lo': torch.tensor(lo),
            'hi': torch.tensor(hi),
            'width': a.width,
            'syn_dim': a.syn_dim,
            'semilla': a.semilla,
        }, f'{OUT}/synfilm_final_s{a.semilla}.pt')
        print(f'Saved {OUT}/synfilm_final_s{a.semilla}.pt')
    else:
        lim = {'dev': ('2024060100', '2024061600'), 'hold': ('2024061600', '2024070100')}[a.bloque]
        ids = np.flatnonzero(times < lim[0])
        blk = np.flatnonzero((times >= lim[0]) & (times < lim[1]))
        ind_tr = ventanas(times, limite=lim[0])[0]
        lo, hi = Y[ids].min((0, 1, 2)), Y[ids].max((0, 1, 2))
        t0 = time.time()
        net = train_model(X, Y, times, horas, ind_tr, ids, st, a.semilla, epocas=a.epocas, width=a.width, syn_dim=a.syn_dim, half_life=a.half_life, jitter=a.jitter)
        P = infer(net, X, horas, indices_all, blk)
        met = eval_score(P, Y, horas, blk, lo, hi)
        met.update(nombre='synfilm', bloque=a.bloque, semilla=a.semilla, segundos=round(time.time() - t0, 1))
        np.savez(f'{OUT}/synfilm_{a.bloque}_s{a.semilla}.npz', blk=blk, pred=P.astype(np.float32), lo=lo, hi=hi)
        with open(f'{OUT}/synfilm_{a.bloque}_s{a.semilla}.json', 'w') as f:
            json.dump(met, f, indent=1)
        print(f'=== SYNFILM {a.bloque} s{a.semilla} ===', json.dumps(met), flush=True)
