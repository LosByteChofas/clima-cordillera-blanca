"""Inferencia de la CNN individual (una sola red) GFS (27 km) -> RH, T, U, V a 3 km sobre la Cordillera Blanca.

    import numpy as np
    from cnn_inferencia import cargar_cnn, predecir
    cnn = cargar_cnn("pesos/modelo_cnn.pt")
    Y = predecir(cnn, X, times)      # X: (horas,17,13,4) GFS = RH %, T K, U, V ; times 'YYYYMMDDHH' UTC -> (horas,70,35,4) en unidades WRF

La ventana de GFS (desfases en horas respecto de t) está en cnn["cfg"]["ventana"]; se forma por timestamp UTC exacto. Si falta una hora de la
ventana, se usa el mapa disponible más cercano en el tiempo dentro de la misma ventana (empate: el más cercano a t, luego el anterior).
El archivo de pesos trae también la grilla y el relieve, por lo que `static.npz` no hace falta.
"""
import math, glob, os
from datetime import datetime, timedelta
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

VARS = ['RH', 'T', 'U', 'V']
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def cargar_cnn(ruta="pesos/modelo_cnn.pt"):
    """Carga el checkpoint (solo tensores y datos simples; weights_only=True)."""
    return torch.load(ruta, map_location="cpu", weights_only=True)


def ordenar_checkpoints(rutas, cks):
    """Orden canónico (ancho, reloj seno/coseno antes que one-hot, semilla, ruta). El promedio en float32 depende del orden de la suma; así el CSV no depende del orden
    en que el shell expanda `net_*.pt` ni del orden de los argumentos (es el orden de la v2: 3 con reloj sen/cos y luego 3 one-hot, semillas 0, 1, 2)."""
    clave = lambda rc: (int(rc[1]['cfg']['ancho']), 0 if rc[1]['cfg']['reloj'] == 'sc' else 1, int(rc[1].get('semilla', 0)), str(rc[0]))
    par = sorted(zip(rutas, cks), key=clave); return [r for r, _ in par], [c for _, c in par]


def buscar_archivo(nombre, carpeta=None):
    """Busca test.npz / static.npz / train.npz en `carpeta`, ./data, la carpeta del paquete o /kaggle/input."""
    aqui = os.path.dirname(os.path.abspath(__file__))
    for c in ([carpeta] if carpeta else []) + ['data', '.', aqui, os.path.join(aqui, 'data'), os.path.join(aqui, '..', 'data'), os.path.join(aqui, '..')]:
        r = os.path.join(c, nombre)
        if os.path.exists(r): return r
    h = glob.glob(f'/kaggle/input/**/{nombre}', recursive=True)
    if h: return h[0]
    raise SystemExit(f"No encuentro {nombre}. Descárgalo de la pestaña Data de la competencia y ponlo en ./data/ (o usa --datos). Ver README.md.")


def ventanas(times, offs):
    """Índices (N, len(offs)) de las filas de t+o por timestamp UTC exacto, hora UTC y nº de huecos. Hueco -> mapa disponible más cercano de la ventana."""
    hs = [datetime.strptime(str(t), '%Y%m%d%H') for t in times]; pos = {t: i for i, t in enumerate(hs)}
    ind = np.zeros((len(hs), len(offs)), np.int64); falta = np.zeros(len(hs), np.int64)
    for i, t in enumerate(hs):
        disp = {o: pos[t + timedelta(hours=o)] for o in offs if (t + timedelta(hours=o)) in pos}
        for j, o in enumerate(offs):
            if o in disp: ind[i, j] = disp[o]
            else: ind[i, j] = disp[min(disp, key=lambda q: (abs(q - o), abs(q), q))]; falta[i] += 1
    return ind, np.array([t.hour for t in hs]), falta


class RedCNN(nn.Module):
    """GFS de la ventana (4 canales por hora) + reloj UTC -> 2 convoluciones en la grilla gruesa -> grid_sample a 3 km -> + relieve y mapa estático aprendido
    -> 2 convoluciones -> anomalía estandarizada; se le suma la anomalía del GFS en t (menos su climatología horaria, reescalada) interpolada a 3 km (residuo_gfs)."""
    def __init__(s, c):
        super().__init__(); s.c = c; w = c['ancho']; s.nv = len(c['ventana']); s.i0 = list(c['ventana']).index(0); npd = 3 if c.get('pendientes') else 1
        s.register_buffer('grid', torch.zeros(1, 70, 35, 2)); s.register_buffer('relieve', torch.zeros(1, npd, 70, 35))
        s.register_buffer('gfs_clim_norm', torch.zeros(24, 4, 17, 13)); s.register_buffer('ratio', torch.ones(1, 4, 1, 1))
        nr = 24 if c['reloj'] == 'onehot' else 2 * c['armonicos']
        s.enc = nn.Sequential(nn.Conv2d(4 * s.nv + c['tconv'] + nr, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        s.tc = nn.Sequential(nn.Conv3d(4, c['tconv'], (s.nv, 3, 3), padding=(0, 1, 1)), nn.GELU()) if c['tconv'] else None
        s.mapa = nn.Parameter(torch.zeros(1, c['estatico'], 70, 35))
        s.dec = nn.Sequential(nn.Conv2d(w + c['estatico'] + npd + (24 if c['reloj_dec'] else 0) + (4 if c.get('gfs_dec') else 0), w, 3, padding=1), nn.GELU(),
                              nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 4, 1))
        d = int(c.get('dil', 0)); s.blq = nn.Sequential(nn.Conv2d(w, w, 3, padding=d, dilation=d), nn.GELU()) if d else None   # bloque residual opcional (experimentos de dilatación); la red final no lo usa

    def forward(s, x, h):                       # x: (B, nv, 17, 13, 4) normalizado; h: (B,) hora UTC
        c = s.c; b = x.shape[0]; seq = x.permute(0, 1, 4, 2, 3).flatten(1, 2); ang = 2 * math.pi * h.float() / 24
        rel = (F.one_hot(h.long(), 24).float() if c['reloj'] == 'onehot' else torch.stack([fn(k * ang) for k in range(1, c['armonicos'] + 1) for fn in (torch.sin, torch.cos)], 1))[:, :, None, None]
        tcs = [s.tc(x.permute(0, 4, 1, 2, 3)).squeeze(2)] if s.tc is not None else []
        f = s.enc(torch.cat((seq, *tcs, rel.expand(-1, -1, 17, 13)), 1))
        if s.blq is not None: f = f + s.blq(f)
        f = F.grid_sample(f, s.grid.expand(b, -1, -1, -1), align_corners=True)
        des = (x[:, s.i0].permute(0, 3, 1, 2) - s.gfs_clim_norm[h.long()]) * s.ratio
        extra = [F.one_hot(h.long(), 24).float()[:, :, None, None].expand(-1, -1, 70, 35)] if c['reloj_dec'] else []
        if c.get('gfs_dec'): extra.append(F.grid_sample(des, s.grid.expand(b, -1, -1, -1), align_corners=True))
        y = s.dec(torch.cat((f, s.relieve.expand(b, -1, -1, -1), s.mapa.expand(b, -1, -1, -1), *extra), 1))
        return (y + F.grid_sample(des, s.grid.expand(b, -1, -1, -1), align_corners=True)).permute(0, 2, 3, 1)


def construir(cnn):
    net = RedCNN(cnn['cfg']); net.load_state_dict(cnn['estado']); return net.eval()


@torch.no_grad()
def predecir(cnn, X, times, bs=128, devolver_huecos=False, recortar=True):
    """Predice (N,70,35,4) en unidades del WRF, recortado al rango del WRF de entrenamiento. Para la hora t usa solo el GFS de las horas t+o, o en la ventana.
    `recortar=False` devuelve la salida cruda (sin recortar): es lo que se promedia en un ensamble (la v2 promedia las salidas y recorta UNA vez al final)."""
    X = np.asarray(X, np.float32); times = np.asarray(times).astype(str); ind, h_, falta = ventanas(times, list(cnn['cfg']['ventana']))
    mu, sd, clim, asd = cnn['mu_x'], cnn['sd_x'], cnn['clim'].to(dev), cnn['asd'].to(dev); net = construir(cnn).to(dev); out = []
    for a in range(0, len(X), bs):
        x = (torch.from_numpy(X[ind[a:a + bs]]) - mu) / sd.clamp_min(1e-6); hh = torch.from_numpy(h_[a:a + bs]).long().to(dev)
        out.append((net(x.to(dev), hh) * asd + clim[hh]).cpu().numpy())
    P = np.concatenate(out)
    if recortar: P = np.clip(P, cnn['lim_lo'].numpy(), cnn['lim_hi'].numpy())
    P = P.astype(np.float32)
    return (P, falta) if devolver_huecos else P


def constantes_comunes(cnns, nombres=None):
    """Comprueba que varios checkpoints comparten ventana, normalización, climatología y límites de recorte (todos entrenados con todo train): es la condición
    para promediar sus salidas en unidades físicas y recortar una sola vez. Devuelve los límites (lo, hi) comunes."""
    ref = cnns[0]
    for i, c in enumerate(cnns[1:], 1):
        n = nombres[i] if nombres else i
        assert list(c['cfg']['ventana']) == list(ref['cfg']['ventana']), f'{n}: ventana distinta'
        for k in ('mu_x', 'sd_x', 'clim', 'asd', 'lim_lo', 'lim_hi'): assert torch.equal(c[k], ref[k]), f'{n}: constante {k} distinta (¿otro corte de entrenamiento?)'
    return ref['lim_lo'].numpy(), ref['lim_hi'].numpy()
