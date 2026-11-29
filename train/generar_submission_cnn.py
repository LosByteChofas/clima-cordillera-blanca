"""Genera el CSV de Kaggle con una CNN o con el PROMEDIO de varias (ensamble): 646 800 filas = 264 horas × 2 450 celdas.

    python generar_submission_cnn.py                                    # una red: pesos/modelo_cnn.pt -> submission_cnn_mejorada.csv
    python generar_submission_cnn.py --pesos pesos/ensamble/net_*.pt --n_esperado 6 --salida submission_ensamble_w128_6redes.csv
    python generar_submission_cnn.py --datos RUTA ...                   # carpeta con test.npz (y sample_submission.csv si está)

Con varias redes se hace lo mismo que la v2 y que la validación: cada red predice en unidades físicas SIN recortar, se promedian las salidas y se recorta
UNA sola vez al rango del WRF de entrenamiento (RH 0–100 %). Antes de promediar se comprueba que todos los checkpoints comparten ventana, normalización,
climatología y límites (todos entrenados con todo train). El script imprime qué checkpoints cargó (archivo, MD5, ancho, reloj, semilla).

Kaggle puntúa cada 3 h (00, 03, …, 21 UTC). id = AAAAMMDDHH_fila_columna (fila 0 = sur, columna 0 = oeste); columnas id,RH,T,U,V en unidades del WRF
(RH %, T kelvin, U y V m/s) con 3 decimales. Se predice toda la serie del test de una vez (las ventanas se forman por timestamp UTC exacto).
"""
import argparse, hashlib, os, time
import numpy as np, pandas as pd
from cnn_inferencia import cargar_cnn, predecir, buscar_archivo, constantes_comunes, ordenar_checkpoints, VARS

ap = argparse.ArgumentParser(); ap.add_argument('--datos', default=None); ap.add_argument('--salida', default='submission_cnn_mejorada.csv')
ap.add_argument('--pesos', nargs='+', default=['pesos/modelo_cnn.pt'], help='uno o varios checkpoints; con varios se promedian sus salidas (ensamble)')
ap.add_argument('--n_esperado', type=int, default=None, help='si se indica, exige exactamente ese número de checkpoints (p. ej. 6)'); a = ap.parse_args()
t0 = time.time(); md5 = lambda ruta: hashlib.md5(open(ruta, 'rb').read()).hexdigest()
rutas = [r for r in a.pesos]; assert a.n_esperado is None or len(rutas) == a.n_esperado, f'se esperaban {a.n_esperado} checkpoints y hay {len(rutas)}: {rutas}'
assert len(set(os.path.abspath(r) for r in rutas)) == len(rutas) or len(rutas) == 1 or os.environ.get('PERMITIR_REPETIDOS'), 'hay checkpoints repetidos'
cks = [cargar_cnn(r) for r in rutas]; rutas, cks = ordenar_checkpoints(rutas, cks); lo, hi = constantes_comunes(cks, rutas) if len(cks) > 1 else (cks[0]['lim_lo'].numpy(), cks[0]['lim_hi'].numpy())
print(f'Checkpoints cargados ({len(cks)}):')
for r, c in zip(rutas, cks): print(f"  {r}  md5={md5(r)[:12]}  ancho={c['cfg']['ancho']}  reloj={c['cfg']['reloj']}  semilla={c.get('semilla', '?')}  ventana={list(c['cfg']['ventana'])}")
te = np.load(buscar_archivo('test.npz', a.datos)); X, tt = te['X'], te['times'].astype(str)
suma = None
for c in cks:                                   # salidas crudas en unidades físicas; se suman en float32 como en la v2
    P_, falta = predecir(c, X, tt, devolver_huecos=True, recortar=False); suma = P_ if suma is None else suma + P_
P = np.clip(suma / len(cks), lo, hi).astype(np.float32); pos = {k: i for i, k in enumerate(tt)}   # promedio de salidas y UN solo recorte
esperados = pd.Series([f'{h}_{r:02d}_{c:02d}' for h in tt if int(h[-2:]) % 3 == 0 for r in range(70) for c in range(35)])
try: ids = pd.read_csv(buscar_archivo('sample_submission.csv', a.datos))['id']; assert set(ids) == set(esperados) and len(ids) == len(esperados), 'sample_submission.csv no coincide con los IDs esperados'
except SystemExit: ids = esperados; print('(sin sample_submission.csv: ids generados con el esquema AAAAMMDDHH_fila_columna)')
p = ids.str.split('_', expand=True); ti, r, c = p[0].map(pos).values, p[1].astype(int).values, p[2].astype(int).values
sub = pd.DataFrame({'id': ids})
for k, v in enumerate(VARS): sub[v] = P[ti, r, c, k].round(3)
assert len(sub) == 646800 and sub['id'].is_unique and np.isfinite(sub[VARS].to_numpy()).all() and set(sub['id']) == set(esperados)
sub.to_csv(a.salida, index=False)
print(f'{a.salida}: {sub.shape} en {time.time() - t0:.0f} s · horas puntuadas con huecos en la ventana: {int((falta[[pos[h] for h in sorted({i.split("_")[0] for i in ids})]] > 0).sum())} · md5={md5(a.salida)}')
