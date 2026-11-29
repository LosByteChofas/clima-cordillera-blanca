"""CANDIDATA 2 (no es el envío base): mezcla del ensamble de 6 CNN de ancho 128 con v3 (base lineal por píxel + 4 U-Net, hasta 24 h de GFS anteriores a t, nunca posteriores).

    python mezcla_v3/generar_submission_mezcla_w128.py --datos data --pesos pesos/ensamble/net_*.pt --n_esperado 6 --salida submission_mezcla_w128_v3.csv

P = w·(promedio de las salidas crudas de las 6 CNN) + (1 − w)·v3, recortada UNA vez al rango del WRF de entrenamiento: la misma receta de la mezcla que ya se midió en Kaggle
(0.48836 con 6 redes de ancho 64 y w = 0.75). Aquí w = 0.85, elegido con dev solo (sobre 6 redes w64); en hold, w = 0.85 da +0.0025 sobre la CNN sola (dev +0.0058).
Puntaje público: PENDIENTE. ANTES de elegirla como envío final: confirmar con los organizadores que se permite más de 3 h de historia del GFS (v3 usa hasta 24 h; la CNN, t−2..t).
Necesita static.npz (v3 lo usa para interpolar el GFS a 3 km)."""
import argparse, hashlib, os, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); RAIZ = os.path.dirname(AQUI); sys.path.insert(0, RAIZ); sys.path.insert(0, AQUI)
import numpy as np, pandas as pd, torch
from cnn_inferencia import cargar_cnn, predecir, buscar_archivo, constantes_comunes, ordenar_checkpoints, VARS
from modelo_v3 import cargar_modelo, predecir_desde_gfs

ap = argparse.ArgumentParser(); ap.add_argument('--datos', default=None); ap.add_argument('--salida', default='submission_mezcla_24w128_v3.csv')
ap.add_argument('--pesos', nargs='+', required=True); ap.add_argument('--n_esperado', type=int, default=24); ap.add_argument('--w_cnn', type=float, default=0.85, help='peso de la CNN en la mezcla (por defecto 0.85)')
ap.add_argument('--v3', default=os.path.join(RAIZ, 'models', 'modelo_v3.pt')); a = ap.parse_args(); t0 = time.time(); md5 = lambda r: hashlib.md5(open(r, 'rb').read()).hexdigest()
assert len(a.pesos) == a.n_esperado, f'se esperaban {a.n_esperado} checkpoints y hay {len(a.pesos)}'; assert 0 < a.w_cnn <= 1
cks = [cargar_cnn(r) for r in a.pesos]; a.pesos, cks = ordenar_checkpoints(a.pesos, cks); lo, hi = constantes_comunes(cks, a.pesos)
print(f'Checkpoints de la CNN ({len(cks)}):'); [print(f"  {r}  md5={md5(r)[:12]}  ancho={c['cfg']['ancho']}  reloj={c['cfg']['reloj']}  semilla={c.get('semilla', '?')}") for r, c in zip(a.pesos, cks)]
print(f'v3: {a.v3}  md5={md5(a.v3)[:12]} · peso de la CNN {a.w_cnn}, peso de v3 {1 - a.w_cnn:.2f}')
te = np.load(buscar_archivo('test.npz', a.datos)); st = np.load(buscar_archivo('static.npz', a.datos)); X, tt = te['X'], te['times'].astype(str)
suma = None
for c in cks: P_, falta = predecir(c, X, tt, devolver_huecos=True, recortar=False); suma = P_ if suma is None else suma + P_
P_cnn = suma / len(cks); P_v3 = predecir_desde_gfs(cargar_modelo(a.v3), X, tt, st).astype(np.float32)          # v3: GFS de las horas <= t (hasta 24 h)
P = np.clip(a.w_cnn * P_cnn + (1 - a.w_cnn) * P_v3, lo, hi).astype(np.float32); pos = {k: i for i, k in enumerate(tt)}
esperados = pd.Series([f'{h}_{r:02d}_{c:02d}' for h in tt if int(h[-2:]) % 3 == 0 for r in range(70) for c in range(35)])
try: ids = pd.read_csv(buscar_archivo('sample_submission.csv', a.datos))['id']; assert set(ids) == set(esperados) and len(ids) == len(esperados)
except SystemExit: ids = esperados
p = ids.str.split('_', expand=True); ti, r, c = p[0].map(pos).values, p[1].astype(int).values, p[2].astype(int).values; sub = pd.DataFrame({'id': ids})
for k, v in enumerate(VARS): sub[v] = P[ti, r, c, k].round(3)
assert len(sub) == 646800 and sub['id'].is_unique and np.isfinite(sub[VARS].to_numpy()).all() and set(sub['id']) == set(esperados)
sub.to_csv(a.salida, index=False); print(f'{a.salida}: {sub.shape} en {time.time() - t0:.0f} s · md5={md5(a.salida)}')
