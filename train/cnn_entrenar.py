"""Experimentos con la CNN con ventana temporal configurable (cfg "ventana": desfases en horas, p. ej. [-2,-1,0] o [-2,-1,0,1,2,3]) (misma estructura que el notebook del equipo, con opciones controladas).
uso: python cnn_exp.py --nombre NOMBRE --bloque dev|hold|final --semilla 0 --cfg '{"residuo":true}'
Guarda out/NOMBRE_BLOQUE_sSEMILLA.npz (predicciones sin recortar de TODAS las horas del bloque) y .json (métricas)."""
import argparse, json, math, os, time
from datetime import datetime, timedelta
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser(); ap.add_argument('--nombre', required=True); ap.add_argument('--bloque', required=True)
ap.add_argument('--semilla', type=int, default=0); ap.add_argument('--cfg', default='{}'); ap.add_argument('--hilos', type=int, default=2); ap.add_argument('--datos', default='data'); ap.add_argument('--salida', default=None); ap.add_argument('--cpu', action='store_true')
ap.add_argument('--prueba_lote', action='store_true', help='comprueba con UN lote corto que el modelo y los datos están en el dispositivo (GPU o CPU) y termina sin entrenar')
a = ap.parse_args()
CFG = dict(residuo=True, pendientes=False, ganancia='no', reloj='sc', perdida='mse', ancho=64, epocas=25, lr=2e-3, wd=1e-4, lote=32, estatico=8, armonicos=1, reloj_dec=False, recorte_residuo=0.0, ventana=[-2, -1, 0], tconv=0, ema=0.0, usar_ema=False, gfs_dec=False, dil=0, ruido=0.0, drop=0.0, vida_media=0.0)
CFG.update(json.loads(a.cfg))
torch.set_num_threads(a.hilos); dev = 'cpu' if a.cpu or not torch.cuda.is_available() else 'cuda'   # GPU si hay (Colab); --cpu la desactiva
DATOS = a.datos.rstrip('/') + '/'; OUT = a.salida or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out'); os.makedirs(OUT, exist_ok=True)
REF = np.array([25.360, 2.0652, 2.6776, 2.0876]); NOM = ('RH', 'T', 'U', 'V')

with np.load(DATOS + 'static.npz') as f: st = {k: f[k] for k in ('dem', 'gfs_lats', 'gfs_lons', 'wrf_lats', 'wrf_lons')}
with np.load(DATOS + 'train.npz') as f: X, Y, times = f['X'], f['Y'], f['times'].astype(str)

OFFS = list(CFG['ventana']); NV = len(OFFS); I0 = OFFS.index(0)
HORAS_UTC = None
def ventanas(ts, offs=None, limite=None):
    """Ventana por timestamp UTC EXACTO: para cada hora t, índices de las filas de t+o (o en `offs`). Si falta esa hora (hueco), se usa el mapa
    disponible dentro de la ventana más cercano en el tiempo (empate: el más cercano a t, luego el anterior). `limite`: timestamps >= limite se tratan
    como no disponibles (entrenamiento estricto: no se usa GFS del período de evaluación). Devuelve (índices (N,nv), hora UTC, nº de huecos por ventana)."""
    offs = OFFS if offs is None else offs
    hs = [datetime.strptime(str(t), '%Y%m%d%H') for t in ts]; pos = {t: i for i, t in enumerate(hs)}
    assert len(pos) == len(hs) and hs == sorted(hs)
    lim = None if limite is None else datetime.strptime(limite, '%Y%m%d%H')
    ind = np.zeros((len(hs), len(offs)), np.int64); falta = np.zeros(len(hs), np.int64)
    for i, t in enumerate(hs):
        disp = {o: pos[t + timedelta(hours=o)] for o in offs if (t + timedelta(hours=o)) in pos and (lim is None or t + timedelta(hours=o) < lim)}
        assert 0 in disp or lim is not None and t >= lim
        for j, o in enumerate(offs):
            if o in disp: ind[i, j] = disp[o]
            else: ind[i, j] = disp[min(disp, key=lambda q: (abs(q - o), abs(q), q))] if disp else i; falta[i] += 1
    return ind, np.array([t.hour for t in hs]), falta
indices, horas, faltan = ventanas(times)           # ventanas con todo el GFS disponible (evaluación / final)
INDICES_TR = indices                               # se sustituye por ventanas estrictas en cada corte (ver __main__)
T_FIN = None                                       # fin del entrenamiento (datetime): origen de la antigüedad para el peso a lo reciente (vida_media, en días)

def geometria():
    lat, lon = np.meshgrid(st['wrf_lats'], st['wrf_lons'], indexing='ij')
    nc = lambda c, e: (c - e[0]) / (e[-1] - e[0]) * 2 - 1
    grid = np.stack([nc(lon, st['gfs_lons']), nc(lat, st['gfs_lats'])], -1); dem = np.asarray(st['dem'], np.float64)
    R = 6371000.0; phi = np.deg2rad(st['wrf_lats'].astype(np.float64)); lam = np.deg2rad(st['wrf_lons'].astype(np.float64))
    este = np.gradient(dem, lam, axis=1) / (R * np.cos(phi)[:, None]); norte = np.gradient(dem, phi, axis=0) / R
    return torch.tensor(grid[None], dtype=torch.float32), torch.tensor(np.stack([dem, este, norte]), dtype=torch.float32)

class Red(nn.Module):
    def __init__(s, c):
        super().__init__(); s.c = c; w = c['ancho']
        grid, rel = geometria(); rel = rel if c['pendientes'] else rel[:1]
        rel = (rel - rel.mean((1, 2), keepdim=True)) / rel.std((1, 2), unbiased=False, keepdim=True).clamp_min(1e-6)
        s.register_buffer('grid', grid); s.register_buffer('relieve', rel[None])
        if c['residuo']:
            s.register_buffer('gfs_clim_norm', torch.zeros(24, 4, 17, 13)); s.register_buffer('ratio', torch.ones(1, 4, 1, 1))
            s.ganancia = {'no': None, 'var': nn.Parameter(torch.ones(1, 4, 1, 1)), 'hora': nn.Parameter(torch.ones(24, 4, 1, 1))}[c['ganancia']]
        s.enc = nn.Sequential(nn.Conv2d(4 * NV + c['tconv'] + (24 if c['reloj'] == 'onehot' else 2 * c['armonicos']), w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        s.tc = nn.Sequential(nn.Conv3d(4, c['tconv'], (NV, 3, 3), padding=(0, 1, 1)), nn.GELU()) if c['tconv'] else None
        s.mapa = nn.Parameter(torch.zeros(1, c['estatico'], 70, 35))
        s.dec = nn.Sequential(nn.Conv2d(w + c['estatico'] + len(rel) + (24 if c['reloj_dec'] else 0) + (4 if c['gfs_dec'] else 0), w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 4, 1))
        # bloque residual pequeño sobre la rejilla GFS (17x13), ANTES de la interpolación: f + GELU(conv3x3 con dilatación `dil`); se crea al final para que el resto de pesos nazca igual que sin bloque
        s.blq = nn.Sequential(nn.Conv2d(w, w, 3, padding=c['dil'], dilation=c['dil']), nn.GELU()) if c['dil'] else None
        s.dr = nn.Dropout2d(c['drop']) if c['drop'] else None   # regularización: apaga mapas de rasgos completos de la rama GFS (solo en entrenamiento)
    def forward(s, x, h):
        b = x.shape[0]; seq = x.permute(0, 1, 4, 2, 3).flatten(1, 2); ang = 2 * math.pi * h.float() / 24
        rel = (F.one_hot(h.long(), 24).float() if s.c['reloj'] == 'onehot' else torch.stack([fn(k * ang) for k in range(1, s.c['armonicos'] + 1) for fn in (torch.sin, torch.cos)], 1))[:, :, None, None]
        tcs = [s.tc(x.permute(0, 4, 1, 2, 3)).squeeze(2)] if s.tc is not None else []
        if s.training and s.c['ruido'] > 0: seq = seq + s.c['ruido'] * torch.randn_like(seq)   # ruido gaussiano (en desviaciones típicas) solo en la rama de rasgos; el atajo residual usa el GFS limpio
        f = s.enc(torch.cat((seq, *tcs, rel.expand(-1, -1, 17, 13)), 1))
        if s.dr is not None: f = s.dr(f)
        if s.blq is not None: f = f + s.blq(f)
        f = F.grid_sample(f, s.grid.expand(b, -1, -1, -1), align_corners=True)
        extra = [F.one_hot(h.long(), 24).float()[:, :, None, None].expand(-1, -1, 70, 35)] if s.c['reloj_dec'] else []
        if s.c['gfs_dec']:
            des0 = (x[:, I0].permute(0, 3, 1, 2) - s.gfs_clim_norm[h.long()]) * s.ratio
            extra.append(F.grid_sample(des0, s.grid.expand(b, -1, -1, -1), align_corners=True))
        f = torch.cat((f, s.relieve.expand(b, -1, -1, -1), s.mapa.expand(b, -1, -1, -1), *extra), 1); y = s.dec(f)
        if s.c['residuo']:
            des = (x[:, I0].permute(0, 3, 1, 2) - s.gfs_clim_norm[h.long()]) * s.ratio
            if s.ganancia is not None: des = des * (s.ganancia[h.long()] if s.c['ganancia'] == 'hora' else s.ganancia)
            y = y + F.grid_sample(des, s.grid.expand(b, -1, -1, -1), align_corners=True)
        return y.permute(0, 2, 3, 1)

def constantes(ids):
    Xs, Ys, hs = X[ids], Y[ids], horas[ids]; clim = np.stack([Ys[hs == h].mean(0) for h in range(24)])
    d = dict(mu=Xs.mean((0, 1, 2)), sd=Xs.std((0, 1, 2)), clim=clim, asd=(Ys - clim[hs]).std((0, 1, 2)), lo=Ys.min((0, 1, 2)), hi=Ys.max((0, 1, 2)))
    return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in d.items()}

def prep(idx_blk, k, xs=None, tr=False):
    xx = torch.as_tensor((X if xs is None else xs)[(INDICES_TR if tr else indices)[idx_blk]]).to(dev); hh = torch.as_tensor(horas[idx_blk], dtype=torch.long).to(dev)
    return (xx - k['mu']) / k['sd'].clamp_min(1e-6), hh

def perdida(pred, y, k, kind):
    if kind == 'mse': return F.mse_loss(pred, y)
    if kind == 'rmse_sum':   # aproxima la métrica: media de RMSE_v / S_v (raíz por minibatch)
        mse_fis = ((pred - y) ** 2).mean((0, 1, 2)) * k['asd'] ** 2
        return (torch.sqrt(mse_fis + 1e-8) / torch.as_tensor(REF, dtype=torch.float32, device=dev)).mean()
    if kind == 'mixta':      # mitad MSE estándar, mitad RMSE/S (suaviza el cambio de pérdida)
        mse_fis = ((pred - y) ** 2).mean((0, 1, 2)) * k['asd'] ** 2
        return 0.5 * F.mse_loss(pred, y) + 0.5 * (torch.sqrt(mse_fis + 1e-8) / torch.as_tensor(REF, dtype=torch.float32, device=dev)).mean()
    raise ValueError(kind)

def entrenar(ids, k, semilla, c):
    torch.manual_seed(semilla); rng = np.random.RandomState(semilla); red = Red(c).to(dev)
    if c['residuo']:
        cg = np.stack([X[ids[horas[ids] == h]].mean(0) for h in range(24)])   # climatología del GFS en t (solo horas de entrenamiento)
        red.gfs_clim_norm.copy_(((torch.as_tensor(cg).to(dev) - k['mu']) / k['sd'].clamp_min(1e-6)).permute(0, 3, 1, 2))
        red.ratio.copy_((k['sd'] / k['asd'].clamp_min(1e-6)).view(1, 4, 1, 1))
    opt = torch.optim.AdamW(red.parameters(), lr=c['lr'], weight_decay=c['wd'])
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c['lr'], total_steps=c['epocas'] * math.ceil(len(ids) / c['lote']))
    orden = ids.copy(); t0 = time.time(); ema = None; PESO = None
    if c['vida_media'] > 0:   # peso a lo reciente: 0.5 ** (antigüedad en días / vida_media), normalizado a media 1 sobre el entrenamiento; solo cambia la pérdida
        edad = np.array([(T_FIN - datetime.strptime(str(t_), '%Y%m%d%H')).total_seconds() / 86400 for t_ in times]); PESO = 0.5 ** (edad / c['vida_media']); PESO = PESO / PESO[ids].mean()
    if c['ema'] > 0: import copy; ema = copy.deepcopy(red); [p.requires_grad_(False) for p in ema.parameters()]
    for ep in range(c['epocas']):
        red.train(); rng.shuffle(orden)
        for i in range(0, len(orden), c['lote']):
            b = orden[i:i + c['lote']]; x, h = prep(b, k, tr=True); y = (torch.as_tensor(Y[b]).to(dev) - k['clim'][h]) / k['asd'].clamp_min(1e-6)
            opt.zero_grad(set_to_none=True); pr = red(x, h)
            l = (((pr - y) ** 2).mean((1, 2, 3)) * torch.as_tensor(PESO[b], dtype=torch.float32, device=dev)).mean() if PESO is not None and c['perdida'] == 'mse' else perdida(pr, y, k, c['perdida'])
            l.backward(); opt.step(); plan.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pr in zip(ema.parameters(), red.parameters()): pe.mul_(c['ema']).add_(pr.detach(), alpha=1 - c['ema'])
        if (ep + 1) % 5 == 0 or ep == 0: print(f'{a.nombre} {a.bloque} s{semilla} época {ep + 1}/{c["epocas"]} · {time.time() - t0:.0f} s', flush=True)
    red.ema_red = ema
    return red

@torch.inference_mode()
def inferir(red, ids_blk, k, xs=None, ix=None, hs=None):
    red.eval(); out = []
    for i in range(0, len(ids_blk), 64):
        b = ids_blk[i:i + 64]; x, h = prep(b, k, xs); out.append((red(x, h) * k['asd'] + k['clim'][h]).cpu().numpy())
    return np.concatenate(out)

def metricas(pred, ids_blk, k):
    P = np.clip(pred, k['lo'].cpu().numpy(), k['hi'].cpu().numpy()); m = horas[ids_blk] % 3 == 0
    err = P[m].astype(np.float64) - Y[ids_blk[m]]; rmse = np.sqrt((err ** 2).mean((0, 1, 2)))
    return dict(score=float(1 - (rmse / REF).mean()), **{n: float(r) for n, r in zip(NOM, rmse)})

def prueba_lote():
    """Un solo paso de entrenamiento (adelante, pérdida, atrás, optimizador) con un lote real: imprime en qué dispositivo están los parámetros, el lote, el objetivo y las
    constantes, y falla si algo quedó en la CPU cuando el dispositivo es la GPU. No guarda nada."""
    ids = np.arange(len(times)); k = {n: v.to(dev) for n, v in constantes(ids).items()}; torch.manual_seed(0); red = Red(CFG).to(dev); b = ids[:CFG['lote']]
    x, h = prep(b, k, tr=True); y = (torch.as_tensor(Y[b]).to(dev) - k['clim'][h]) / k['asd'].clamp_min(1e-6)
    opt = torch.optim.AdamW(red.parameters(), lr=CFG['lr'], weight_decay=CFG['wd']); t_ = time.time()
    red.train(); opt.zero_grad(set_to_none=True); pr = red(x, h); l = F.mse_loss(pr, y); l.backward(); opt.step()
    if dev == 'cuda': torch.cuda.synchronize()
    dispositivos = dict(parametros=str(next(red.parameters()).device), lote_GFS=str(x.device), hora=str(h.device), objetivo=str(y.device), constantes=str(k['mu'].device), salida=str(pr.device))
    print(f"dispositivo elegido: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == 'cuda' else '') + f" · torch {torch.__version__} · cuda disponible: {torch.cuda.is_available()}")
    print('  tensores en:', dispositivos)
    print(f"  pérdida del lote: {float(l.detach()):.4f} (finita: {bool(torch.isfinite(l))}) · un paso: {time.time() - t_:.2f} s" + (f" · memoria GPU usada: {torch.cuda.memory_allocated() / 1e6:.0f} MB" if dev == 'cuda' else ''))
    assert torch.isfinite(l), 'la pérdida del lote no es finita'
    if dev == 'cuda': assert all(v.startswith('cuda') for v in dispositivos.values()), f'hay tensores fuera de la GPU: {dispositivos}'
    print('  OK: el modelo y los datos están en', dev)

if __name__ == '__main__':
    if a.prueba_lote: prueba_lote()
    elif a.bloque == 'final':
        ids = np.arange(len(times)); t_f = time.time(); k = {n: v.to(dev) for n, v in constantes(ids).items()}; T_FIN = datetime(2024, 7, 1)
        red = entrenar(ids, k, a.semilla, CFG); red = red.ema_red if CFG['usar_ema'] else red
        torch.save(dict(cfg=CFG, estado={n: v.cpu() for n, v in red.state_dict().items()}, constantes={n: v.cpu() for n, v in k.items()}, semilla=a.semilla), f'{OUT}/{a.nombre}_final_s{a.semilla}.pt')
        print('final guardado', time.time() - t_f, flush=True)
    else:
        lim = {'dev': ('2024060100', '2024061600'), 'hold': ('2024061600', '2024070100')}[a.bloque]
        T_FIN = datetime.strptime(lim[0], '%Y%m%d%H'); ids = np.flatnonzero(times < lim[0]); blk = np.flatnonzero((times >= lim[0]) & (times < lim[1])); t0 = time.time()
        INDICES_TR = ventanas(times, limite=lim[0])[0]
        k = {n: v.to(dev) for n, v in constantes(ids).items()}; red = entrenar(ids, k, a.semilla, CFG); P = inferir(red, blk, k)
        Pe = inferir(red.ema_red, blk, k) if red.ema_red is not None else None
        if CFG['usar_ema']: red, P, Pe = red.ema_red, Pe, P
        torch.save(dict(cfg=CFG, estado={n: v.cpu() for n, v in red.state_dict().items()}, constantes={n: v.cpu() for n, v in k.items()}, semilla=a.semilla, entrena_antes_de=lim[0]), f'{OUT}/{a.nombre}_{a.bloque}_s{a.semilla}.pt')
        met = metricas(P, blk, k)
        if Pe is not None: met['score_ema'] = metricas(Pe, blk, k)['score']
        met.update(nombre=a.nombre, bloque=a.bloque, semilla=a.semilla, cfg=CFG, segundos=time.time() - t0)
        np.savez(f'{OUT}/{a.nombre}_{a.bloque}_s{a.semilla}.npz', blk=blk, pred=P.astype(np.float32), faltan=faltan[blk], **({'pred_ema': Pe.astype(np.float32)} if Pe is not None else {}), lo=k['lo'].cpu().numpy(), hi=k['hi'].cpu().numpy())
        json.dump(met, open(f'{OUT}/{a.nombre}_{a.bloque}_s{a.semilla}.json', 'w'), indent=1); print(json.dumps({k_: v for k_, v in met.items() if k_ != 'cfg'}), flush=True)
