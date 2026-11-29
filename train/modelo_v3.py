"""Inferencia del modelo final de la hackathon (misma lógica y mismos pesos que `train/submission_notebook.ipynb`).

El modelo final es la mezcla de dos modelos: (a) base lineal por píxel + ensamble de U-Net (`pesos/modelo.pt`, peso 0.25) y
(b) ensamble de 6 redes de la CNN mejorada de 3 h (`pesos/modelo_cnn.pt`, peso 0.75), recortada al rango del WRF de train.

Uso en el producto:

    from modelo_final import cargar_modelo, cargar_cnn, predecir
    modelo, cnn = cargar_modelo("pesos/modelo.pt"), cargar_cnn("pesos/modelo_cnn.pt")
    # X: (horas, 17, 13, 4) = RH (%), T (K), U, V (m/s): serie horaria CONSECUTIVA del GFS con >= 24 h de historia
    # times: 'YYYYMMDDHH' en UTC (np.array de str).  static: np.load("data/static.npz")
    Y = predecir(modelo, cnn, X, times, static)      # (horas, 70, 35, 4) en 3 km: RH (%), T (K), U, V (m/s)

El modelo es CAUSAL: la salida de la hora t usa solo el GFS de las horas <= t (24 h de historia el U-Net; t-2..t la CNN).
Con `get_gfs_forecast(past_hours=24, ...)` el producto descarga ese historial. Las primeras 23 h de la serie
(sin 24 h de historia completa) se predicen con una ventana más corta y son menos precisas: descártalas o pide más `past_hours`.
"""
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import map_coordinates, uniform_filter
import datetime as dt

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
VARS = ['RH', 'T', 'U', 'V']


def cargar_modelo(ruta="pesos/modelo.pt"):
    """carga los pesos (solo tensores y constantes; sin estado del optimizador)"""
    return torch.load(ruta, map_location="cpu", weights_only=True)


def cargar_cnn(ruta="pesos/modelo_cnn.pt"):
    """carga los pesos de la CNN simple (solo tensores y constantes), incluido el rango de recorte"""
    return torch.load(ruta, map_location="cpu", weights_only=True)


S = np.array([25.360, 2.0652, 2.6776, 2.0876])

horas_desde_2024 = lambda ts: np.array([(dt.datetime.strptime(s, '%Y%m%d%H') - dt.datetime(2024, 1, 1)).total_seconds() / 3600 for s in ts])

hora_utc = lambda ts: np.array([int(s[-2:]) for s in ts])

def interp_wrf(X, st):
    """GFS (N,17,13,C) -> grilla WRF (N,70,35,C), bilineal con las coordenadas reales (GFS: fila 0 = norte; WRF: fila 0 = sur)"""
    glat, glon, wlat, wlon = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons']
    ri = (glat[0] - wlat) / (glat[0] - glat[1]); ci = (wlon - glon[0]) / (glon[1] - glon[0])
    RI, CI = np.meshgrid(ri, ci, indexing='ij')
    out = np.empty((len(X), 70, 35, X.shape[3]), np.float32)
    for n in range(len(X)):
        for v in range(X.shape[3]): out[n, :, :, v] = map_coordinates(X[n, :, :, v], [RI, CI], order=1, mode='nearest')
    return out

def media_pasada(A, T, back):
    """promedio de las horas en [t − back, t] (SOLO pasado). A: (N,...) ordenado por hora T (en horas)"""
    N = len(T); flat = A.reshape(N, -1).astype(np.float64)
    cs = np.vstack([np.zeros((1, flat.shape[1])), np.cumsum(flat, 0)])
    lo = np.searchsorted(T, T - back, 'left'); hi = np.searchsorted(T, T, 'right')
    return ((cs[hi] - cs[lo]) / (hi - lo)[:, None]).astype(np.float32).reshape(A.shape)

def contexto(X):
    """(N,17,13,4) -> (N,17,13,16): gradientes y diferencias con la media regional 3×3 y 5×5 del GFS (solo la hora t)"""
    gr, gc = np.gradient(X, axis=1), np.gradient(X, axis=2)
    s3 = uniform_filter(X, size=(1, 3, 3, 1), mode='nearest') - X
    s5 = uniform_filter(X, size=(1, 5, 5, 1), mode='nearest') - X
    return np.concatenate([gr, gc, s3, s5], 3).astype(np.float32)

def armonicos(h, K=3):
    a = 2 * np.pi * np.asarray(h) / 24; return np.stack([f(k * a) for k in range(1, K + 1) for f in (np.sin, np.cos)], 1)

def feats_lineales(xi, rm, r3, h, cm):
    """(n,70,35,4) x3 + hora -> (n,2450,38). Todo depende solo de la hora t y de su pasado."""
    n = len(xi); P = 70 * 35; H = armonicos(h)
    cur, dm, d3 = xi.reshape(n, P, 4), rm.reshape(n, P, 4), r3.reshape(n, P, 4)
    parts = [dm, cur - dm, d3 - cur, np.broadcast_to(H[:, None, :], (n, P, H.shape[1]))]
    for v in (0, 1):                                                   # ciclo diario x nivel de RH y T (cm: constante fija de train)
        for f in (0, 1): parts.append(H[:, None, f:f + 1] * (dm[:, :, v:v + 1] - cm[v]))
    for v in range(4):                                                 # amplitud del ciclo diario: anomalía instantánea x armónicos 1 y 2
        for f in (0, 1, 2, 3): parts.append(H[:, None, f:f + 1] * (cur[:, :, v:v + 1] - dm[:, :, v:v + 1]))
    return np.concatenate(parts, 2).astype(np.float32)

def predecir_lote(xi, rm, r3, h, M, cm, chunk=400):
    W, Fm, Ym = M
    out = [np.einsum('npi,pik->npk', feats_lineales(xi[a:a + chunk], rm[a:a + chunk], r3[a:a + chunk], h[a:a + chunk], cm) - Fm, W) + Ym
           for a in range(0, len(xi), chunk)]
    return np.concatenate(out).reshape(-1, 70, 35, 4).astype(np.float32)

def feats_cnn(idx, xi, rm, r3, base, ctx, h, nm, stat):
    """features de la U-Net para las horas `idx` -> (len(idx), 38, 70, 35) float16"""
    f = np.concatenate([(base[idx] - nm['mu']) / nm['sd'], (xi[idx] - nm['xm']) / nm['xs'], (rm[idx] - nm['xm']) / nm['xs'],
                        (r3[idx] - xi[idx]) / nm['xs'] * 3], 3).transpose(0, 3, 1, 2)
    ang = 2 * np.pi * h[idx] / 24
    hc = np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], 1)[:, :, None, None] * np.ones((1, 1, 70, 35))
    cx = (ctx[idx] / nm['ctx_sd']).astype(np.float32).transpose(0, 3, 1, 2)
    return np.concatenate([f, hc, np.broadcast_to(stat[None], (len(idx),) + stat.shape), cx], 1).astype(np.float16)

def construir(xi, rm, r3, base, ctx, h, nm, stat, chunk=200):
    out = np.empty((len(xi), 38, 70, 35), np.float16)
    for a in range(0, len(xi), chunk):
        j = np.arange(a, min(a + chunk, len(xi))); out[a:a + len(j)] = feats_cnn(j, xi, rm, r3, base, ctx, h, nm, stat)
    return out

def pad(x): return F.pad(x, (2, 3, 1, 1), mode='replicate')                       # 70x35 -> 72x40 (divisible por 4)

def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU())

class Net(nn.Module):
    def __init__(s, cin=38, b=24):
        super().__init__()
        s.e1, s.e2, s.e3 = blk(cin, b), blk(b, 2 * b), blk(2 * b, 4 * b)
        s.u2, s.u1, s.out = blk(4 * b + 2 * b, 2 * b), blk(2 * b + b, b), nn.Conv2d(b, 4, 1)
        nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)                  # arranca igual que la base lineal
    def forward(s, x):
        x = pad(x); a = s.e1(x); b_ = s.e2(F.avg_pool2d(a, 2)); c = s.e3(F.avg_pool2d(b_, 2))
        u = s.u2(torch.cat([F.interpolate(c, size=b_.shape[2:], mode='bilinear', align_corners=False), b_], 1))
        u = s.u1(torch.cat([F.interpolate(u, size=a.shape[2:], mode='bilinear', align_corners=False), a], 1))
        return s.out(u)[:, :, 1:-1, 2:-3]

@torch.no_grad()
def residuo_unet(net, F_):
    """residuo que predice la red, en unidades físicas (N,70,35,4)"""
    net = net.to(dev).eval(); out = []
    for a in range(0, len(F_), 64): out.append(net(torch.from_numpy(F_[a:a + 64]).float().to(dev)).cpu().numpy())
    return np.concatenate(out).transpose(0, 2, 3, 1) * S

def predecir_desde_gfs(modelo, X, times, st):
    """X: (N,17,13,4) = RH (%), T (K), U, V (m/s), serie horaria consecutiva; times: 'YYYYMMDDHH' en UTC. Devuelve (N,70,35,4).
    Para la hora t solo usa el GFS de las horas <= t. Las primeras 23 h de la serie tienen ventana de 24 h incompleta."""
    X = np.asarray(X, np.float32); T = horas_desde_2024(times); h = hora_utc(times); times = np.asarray(times)
    xi = interp_wrf(X, st); rm, r3 = media_pasada(xi, T, 23), media_pasada(xi, T, 2); ctx = interp_wrf(contexto(X), st)
    R = {k: v.numpy() for k, v in modelo['ridge'].items()}; nm = {k: v.numpy() for k, v in modelo['norm'].items()}
    base = predecir_lote(xi, rm, r3, h, (R['W'], R['Fm'], R['Ym']), R['cm'])
    Fe = construir(xi, rm, r3, base, ctx, h, nm, modelo['stat'].numpy()); res = 0
    for sd in modelo['unets']:
        net = Net(Fe.shape[1]); net.load_state_dict(sd); res = res + residuo_unet(net, Fe)
    return base + res / len(modelo['unets'])

def ventanas_cnn(X, times):
    """(N,17,13,4) -> (N,3,17,13,4): GFS de las horas t-2, t-1 y t. Si falta una hora previa usa la de t. Solo pasado."""
    ts = pd.to_datetime(np.asarray(times), format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), 3) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate([2, 1, 0]):
            idx = pos.get(k - pd.Timedelta(hours=lag), None); out[i, j] = X[idx] if idx is not None else X[i]
    return out


class RedCNN(nn.Module):
    """GFS t-2..t (12 canales) + reloj UTC (one-hot de 24 canales, o sen/cos) en la grilla gruesa -> grid_sample a 3 km -> + relieve (1) y mapa estático
    aprendido (8) -> 2 convoluciones -> anomalía estandarizada. Además se suma la anomalía del GFS de la hora t (menos su climatología
    horaria, reescalada) interpolada a 3 km (`residuo_gfs`). Los nombres de los parámetros coinciden con los del entrenamiento."""
    def __init__(s, w=64, estatico=8, reloj='onehot'):
        super().__init__()
        s.reloj = reloj; nr = 24 if reloj == 'onehot' else 2
        s.register_buffer('grid', torch.zeros(1, 70, 35, 2)); s.register_buffer('relieve', torch.zeros(1, 1, 70, 35))
        s.register_buffer('gfs_clim_norm', torch.zeros(24, 4, 17, 13)); s.register_buffer('ratio', torch.ones(1, 4, 1, 1))
        s.enc = nn.Sequential(nn.Conv2d(12 + nr, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        s.mapa = nn.Parameter(torch.zeros(1, estatico, 70, 35))
        s.dec = nn.Sequential(nn.Conv2d(w + estatico + 1, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 4, 1))

    def forward(s, x, h):                       # x: (B,3,17,13,4) normalizado, h: (B,) hora UTC (int)
        b = x.shape[0]; seq = x.permute(0, 1, 4, 2, 3).flatten(1, 2)
        if s.reloj == 'onehot': rel = F.one_hot(h.long(), 24).float()
        else: ang = 2 * np.pi * h.float() / 24; rel = torch.stack([torch.sin(ang), torch.cos(ang)], 1)
        rel = rel[:, :, None, None].expand(-1, -1, 17, 13)
        f = F.grid_sample(s.enc(torch.cat((seq, rel), 1)), s.grid.expand(b, -1, -1, -1), align_corners=True)
        y = s.dec(torch.cat((f, s.relieve.expand(b, -1, -1, -1), s.mapa.expand(b, -1, -1, -1)), 1))
        des = (x[:, -1].permute(0, 3, 1, 2) - s.gfs_clim_norm[h.long()]) * s.ratio
        return (y + F.grid_sample(des, s.grid.expand(b, -1, -1, -1), align_corners=True)).permute(0, 2, 3, 1)


@torch.no_grad()
def predecir_cnn_red(net, Wn, h_, K, bs=128):
    """anomalía estandarizada -> unidades físicas: climatología de esa hora + anomalía × desviación"""
    net = net.to(dev).eval(); clim = torch.tensor(K['clim'], dtype=torch.float32, device=dev); asd = torch.tensor(K['asd'], dtype=torch.float32, device=dev); out = []
    for a in range(0, len(Wn), bs):
        x = torch.from_numpy(np.ascontiguousarray(Wn[a:a + bs])).float().to(dev); hh = torch.from_numpy(h_[a:a + bs]).long().to(dev)
        out.append((net(x, hh) * asd + clim[hh]).cpu().numpy())
    return np.concatenate(out)


def predecir_cnn(cnn, X, times, st=None):
    """CNN mejorada (3 h de GFS) a partir de una serie horaria. X: (N,17,13,4) consecutiva; times: 'YYYYMMDDHH' UTC. Devuelve (N,70,35,4).
    Para la hora t solo usa el GFS de t-2, t-1 y t. Promedia las 6 redes."""
    X = np.asarray(X, np.float32); times = np.asarray(times).astype(str); h_ = hora_utc(times)
    K = {k: cnn[k].numpy() for k in ('mu_x', 'sd_x', 'clim', 'asd')}
    Wn = ((ventanas_cnn(X, times) - K['mu_x']) / np.maximum(K['sd_x'], 1e-6)).astype(np.float32); out = 0
    for sd, rl in zip(cnn['nets'], cnn['relojes']):
        net = RedCNN(reloj=rl); net.load_state_dict(sd); out = out + predecir_cnn_red(net, Wn, h_, K)
    return out / len(cnn['nets'])

def predecir_mezcla(modelo, cnn, X, times, st, w=None):
    """Modelo final: (1 - w)·(base lineal + U-Net) + w·CNN mejorada, recortado al rango del WRF de train. X: (N,17,13,4) serie horaria consecutiva del GFS
    con >= 24 h de historia (la CNN usa t-2..t). Para la hora t solo usa el GFS de las horas <= t. Devuelve (N,70,35,4).
    w: peso de la CNN (por defecto el guardado en `cnn`, 0.75); con w = 1 solo se usa la CNN (3 h de historia) y no se evalúa el U-Net."""
    w = float(cnn['w_cnn']) if w is None else float(w); P = w * predecir_cnn(cnn, X, times, st)
    if w < 1: P = P + (1 - w) * predecir_desde_gfs(modelo, X, times, st)
    return np.clip(P, cnn['lim_lo'].numpy(), cnn['lim_hi'].numpy()).astype(np.float32)


def predecir(modelo, cnn, X, times, static, w=None):
    """modelo final (mezcla recortada) con `static` = np.load("data/static.npz"); w = peso de la CNN (None = el guardado, 0.75; 1 = solo la CNN)"""
    return predecir_mezcla(modelo, cnn, X, times, static, w)
