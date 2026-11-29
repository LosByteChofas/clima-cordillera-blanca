"""Physics-Informed Dilated ResNet + Global Spatial Attention (PhysAttenNet) for 3km WRF Downscaling.

Key CS & Physics improvements over baseline CNN/ConvNeXt:
1. Direct Physical GFS Residual: Y_pred = GFS_interp(t) + delta_net(...) -> immune to Feb-Jun vs Jul-Aug mean shift.
2. No memorized 70x35 static_map parameter (prevents overfitting wet-season spatial residuals).
3. Explicit physics features: temporal tendencies (t - t-1, t - t-2), GFS spatial gradients,
   orographic wind forcing (v . grad(DEM), cross-slope), wind speed, and dewpoint proxy.
4. Multi-scale dilated convolutions (d=1,2,4) + Global Spatial Self-Attention on 35x17 tokens (no MaxPool loss).
5. Recency weighting (half-life in days) + Spatial Dropout2d + EMA + CompetitionMetricLoss.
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

    # Unnormalized slopes for physical orographic forcing (v . grad(dem))
    slopes = np.stack([norm_s(dz_dx), norm_s(dz_dy)], axis=0)
    return (
        torch.tensor(grid[None], dtype=torch.float32),
        torch.tensor(topo[None], dtype=torch.float32),
        torch.tensor(slopes[None], dtype=torch.float32),
    )


class DilatedResBlock(nn.Module):
    def __init__(self, dim, dilation=1, drop=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, dim)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, dim)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return F.gelu(x + h)


class GlobalSpatialAttention(nn.Module):
    """Self-attention over 2x2 pooled tokens (35x17 = 595 tokens) to capture valley-wide synoptic flow."""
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
        t = self.down(x)  # (B, C, 35, 17)
        ht, wt = t.shape[2], t.shape[3]
        tokens = t.flatten(2).transpose(1, 2) + self.pos[:, :ht * wt, :]
        tokens = self.attn(tokens)
        out = tokens.transpose(1, 2).reshape(B, C, ht, wt)
        out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=True)
        return x + self.proj(out)


class PhysAttenNet(nn.Module):
    def __init__(self, grid, topo, slopes, width=96, drop=0.12):
        super().__init__()
        self.register_buffer('grid', grid)
        self.register_buffer('topo', topo)
        self.register_buffer('slopes', slopes)
        self.register_buffer('mu_x', torch.zeros(1, 1, 1, 4))
        self.register_buffer('sd_x', torch.ones(1, 1, 1, 4))

        # Channels at 70x35:
        # 12 (GFS 3 steps) + 8 (temporal diffs) + 8 (spatial grads) + 4 (orographic + wind speed + dew proxy)
        # + 6 (topo) + 4 (clock) = 42 channels
        in_ch = 42
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
        )
        self.b1 = DilatedResBlock(width, dilation=1, drop=drop)
        self.b2 = DilatedResBlock(width, dilation=2, drop=drop)
        self.b3 = DilatedResBlock(width, dilation=4, drop=drop)
        self.attn = GlobalSpatialAttention(width, heads=4, drop=drop)
        self.b4 = DilatedResBlock(width, dilation=1, drop=drop)

        # Separate lightweight heads for thermodynamics (RH, T) and dynamics (U, V)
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
        # Scale residual output softly near physical std
        self.register_buffer('res_scale', torch.tensor([10.0, 2.0, 2.0, 2.0]).view(1, 4, 1, 1))

    def forward(self, x_raw, h):
        # x_raw: (B, 3, 17, 13, 4) in physical units
        B = x_raw.shape[0]
        x_norm = (x_raw - self.mu_x) / self.sd_x.clamp_min(1e-6)

        # Interpolate GFS raw at t and normalized sequence to 70x35
        gfs_t_raw = x_raw[:, I0].permute(0, 3, 1, 2)  # (B, 4, 17, 13)
        grid_b = self.grid.expand(B, -1, -1, -1)
        gfs_t_hi_raw = F.grid_sample(gfs_t_raw, grid_b, align_corners=True)  # (B, 4, 70, 35)

        x_seq = x_norm.permute(0, 1, 4, 2, 3).flatten(1, 2)  # (B, 12, 17, 13)
        gfs_seq_hi = F.grid_sample(x_seq, grid_b, align_corners=True)  # (B, 12, 70, 35)

        # Temporal tendencies in normalized space
        dt1 = gfs_seq_hi[:, 8:12] - gfs_seq_hi[:, 4:8]   # t - (t-1)
        dt2 = gfs_seq_hi[:, 8:12] - gfs_seq_hi[:, 0:4]   # t - (t-2)

        # Spatial gradients of GFS at t
        gx = gfs_seq_hi[:, 8:12]
        grad_x = F.pad(gx[:, :, :, 1:] - gx[:, :, :, :-1], (0, 1, 0, 0))
        grad_y = F.pad(gx[:, :, 1:, :] - gx[:, :, :-1, :], (0, 0, 0, 1))

        # Orographic forcing: u*dz/dx + v*dz/dy, cross-slope, wind speed, dewpoint proxy
        u_hi = gx[:, 2:3]
        v_hi = gx[:, 3:4]
        sx = self.slopes[:, 0:1].expand(B, -1, -1, -1)
        sy = self.slopes[:, 1:2].expand(B, -1, -1, -1)
        oro_up = u_hi * sx + v_hi * sy
        oro_cross = u_hi * sy - v_hi * sx
        wspd = torch.sqrt(u_hi ** 2 + v_hi ** 2 + 1e-6)
        # Dewpoint depression proxy: (100 - RH) * (T_c / 50)
        dew_proxy = (100.0 - gfs_t_hi_raw[:, 0:1]) * ((gfs_t_hi_raw[:, 1:2] - 273.15) / 50.0) / 20.0

        # Cyclic clock
        ang = 2 * math.pi * h.float() / 24.0
        reloj = torch.stack([
            torch.sin(ang), torch.cos(ang),
            torch.sin(2 * ang), torch.cos(2 * ang)
        ], 1)[:, :, None, None].expand(B, 4, 70, 35)

        topo_b = self.topo.expand(B, -1, -1, -1)
        feat = torch.cat([
            gfs_seq_hi, dt1, dt2, grad_x, grad_y,
            oro_up, oro_cross, wspd, dew_proxy,
            topo_b, reloj
        ], dim=1)

        z = self.stem(feat)
        z = self.b1(z)
        z = self.b2(z)
        z = self.b3(z)
        z = self.attn(z)
        z = self.b4(z)

        zt = torch.cat([z, topo_b], dim=1)
        delta_thermo = self.head_thermo(zt)
        delta_wind = self.head_wind(zt)
        delta = torch.cat([delta_thermo, delta_wind], dim=1) * self.res_scale

        pred = gfs_t_hi_raw + delta
        return pred.permute(0, 2, 3, 1)  # (B, 70, 35, 4)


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


def train_model(X, Y, times, horas, indices_tr, ids, st, semilla, epocas=30, lr=1.2e-3, lote=32, width=96, drop=0.12, half_life=60.0):
    torch.manual_seed(semilla)
    np.random.seed(semilla)
    grid, topo, slopes = build_static_tensors(st)
    net = PhysAttenNet(grid, topo, slopes, width=width, drop=drop).to(dev)

    Xs = X[ids]
    net.mu_x.copy_(torch.tensor(Xs.mean((0, 1, 2)), dtype=torch.float32, device=dev).view(1, 1, 1, 4))
    net.sd_x.copy_(torch.tensor(Xs.std((0, 1, 2)), dtype=torch.float32, device=dev).view(1, 1, 1, 4))

    # Recency weights (May/June weighted higher than Feb/Mar)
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
            hb = torch.as_tensor(horas[b], dtype=torch.long, device=dev)
            yb = torch.as_tensor(Y[b], device=dev)
            wb = torch.as_tensor(weights[b], device=dev)

            # Weight %3 == 0 hours slightly more (1.2x) since competition evaluates 3-hourly
            h3_w = torch.where(hb % 3 == 0, 1.2, 0.9)
            wb = wb * h3_w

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

        if (ep + 1) % 5 == 0 or ep == 0:
            print(f'PhysAttenNet s{semilla} ep {ep + 1}/{epocas} ({time.time() - t0:.1f}s)', flush=True)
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
    ap.add_argument('--epocas', type=int, default=30)
    ap.add_argument('--width', type=int, default=96)
    ap.add_argument('--half_life', type=float, default=60.0)
    ap.add_argument('--salida', default=None)
    a = ap.parse_args()

    OUT = a.salida or os.path.join(RAIZ, 'experimentos', 'out')
    os.makedirs(OUT, exist_ok=True)
    st, X, Y, times = load_data()
    indices_all, horas, _ = ventanas(times)

    if a.bloque == 'final':
        ids = np.arange(len(times))
        lo = Y.min((0, 1, 2))
        hi = Y.max((0, 1, 2))
        net = train_model(X, Y, times, horas, indices_all, ids, st, a.semilla, epocas=a.epocas, width=a.width, half_life=a.half_life)
        torch.save({
            'estado': {k: v.cpu() for k, v in net.state_dict().items()},
            'lo': torch.tensor(lo),
            'hi': torch.tensor(hi),
            'width': a.width,
            'semilla': a.semilla,
        }, f'{OUT}/physatten_final_s{a.semilla}.pt')
        print(f'Saved {OUT}/physatten_final_s{a.semilla}.pt')
    else:
        lim = {'dev': ('2024060100', '2024061600'), 'hold': ('2024061600', '2024070100')}[a.bloque]
        ids = np.flatnonzero(times < lim[0])
        blk = np.flatnonzero((times >= lim[0]) & (times < lim[1]))
        ind_tr = ventanas(times, limite=lim[0])[0]
        lo = Y[ids].min((0, 1, 2))
        hi = Y[ids].max((0, 1, 2))
        t0 = time.time()
        net = train_model(X, Y, times, horas, ind_tr, ids, st, a.semilla, epocas=a.epocas, width=a.width, half_life=a.half_life)
        P = infer(net, X, horas, indices_all, blk)
        met = eval_score(P, Y, horas, blk, lo, hi)
        met.update(nombre='physatten', bloque=a.bloque, semilla=a.semilla, segundos=round(time.time() - t0, 1))
        np.savez(f'{OUT}/physatten_{a.bloque}_s{a.semilla}.npz', blk=blk, pred=P.astype(np.float32), lo=lo, hi=hi)
        with open(f'{OUT}/physatten_{a.bloque}_s{a.semilla}.json', 'w') as f:
            json.dump(met, f, indent=1)
        print(f'=== PHYSATTEN {a.bloque} s{a.semilla} ===', json.dumps(met), flush=True)
