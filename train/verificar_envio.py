"""Verificación formal de un CSV de envío y, si se indican los checkpoints, de que se regenera desde ellos (≈ 2–3 min en CPU con 6 redes).

    python verificar_envio.py --csv submission_ensamble_w128_6redes.csv --pesos pesos/ensamble/net_*.pt --n_esperado 6 \
                              --referencia submission_cnn_mejorada.csv --datos data

Comprueba: columnas exactas `id,RH,T,U,V` · 646 800 filas (264 horas × 2 450 celdas) · IDs únicos, los esperados y en el orden canónico (hora, fila, columna; el de
sample_submission.csv si existe) · todos los valores finitos · unidades y rangos (RH %, T kelvin, U y V m/s; dentro del rango del WRF de entrenamiento) · 3 decimales ·
(con --pesos) recargar los checkpoints reproduce sus salidas, el GFS fuera de la ventana no cambia la hora t, y el CSV coincide con el promedio de las salidas de los
checkpoints recortado una vez (receta de la v2) · (con --referencia) MD5 distinto y diferencia frente al envío anterior. Termina con código 1 si algo falla."""
import argparse, glob, hashlib, os, sys
import numpy as np, pandas as pd
from cnn_inferencia import cargar_cnn, predecir, buscar_archivo, constantes_comunes, ordenar_checkpoints, VARS

ap = argparse.ArgumentParser(); ap.add_argument('--csv', required=True); ap.add_argument('--datos', default=None); ap.add_argument('--pesos', nargs='*', default=[])
ap.add_argument('--n_esperado', type=int, default=None); ap.add_argument('--referencia', default=None); a = ap.parse_args()
fallos = []
def ok(c, m):
    print(('OK    ' if c else 'FALLA ') + m, flush=True)
    if not c: fallos.append(m)
    return c
md5 = lambda ruta: hashlib.md5(open(ruta, 'rb').read()).hexdigest()
te = np.load(buscar_archivo('test.npz', a.datos)); X, tt = te['X'].astype(np.float32), te['times'].astype(str); pos = {k: i for i, k in enumerate(tt)}
print(f'Archivo: {a.csv} · {os.path.getsize(a.csv) / 1e6:.1f} MB · md5 {md5(a.csv)}')
sub = pd.read_csv(a.csv)
ok(list(sub.columns) == ['id'] + VARS, f'columnas exactas y en orden: {list(sub.columns)}')
ok(len(sub) == 646800 == 264 * 2450, f'{len(sub)} filas (264 horas × 2 450 celdas = 646 800)')
esperados = pd.Series([f'{h}_{r:02d}_{c:02d}' for h in tt if int(h[-2:]) % 3 == 0 for r in range(70) for c in range(35)])
ok(sub['id'].is_unique and set(sub['id']) == set(esperados), f'IDs únicos ({sub["id"].nunique()}) y exactamente los esperados del test')
try: orden = pd.read_csv(buscar_archivo('sample_submission.csv', a.datos))['id']; ref_orden = 'sample_submission.csv'
except SystemExit: orden, ref_orden = esperados, 'el orden canónico (hora, fila, columna)'
ok(sub['id'].tolist() == orden.tolist(), f'el orden de los IDs coincide con {ref_orden}')
V = sub[VARS].to_numpy(dtype=np.float64); ok(bool(np.isfinite(V).all()) and not sub[VARS].isna().any().any(), 'todos los valores son finitos (sin NaN ni infinitos)')
ok(bool(np.allclose(V * 1000, np.round(V * 1000), atol=1e-6)), 'valores con 3 decimales')
if a.pesos:
    rutas = [r for r in a.pesos]; assert a.n_esperado is None or len(rutas) == a.n_esperado, f'se esperaban {a.n_esperado} checkpoints y hay {len(rutas)}'
    cks = [cargar_cnn(r) for r in rutas]; rutas, cks = ordenar_checkpoints(rutas, cks); lo, hi = constantes_comunes(cks, rutas) if len(cks) > 1 else (cks[0]['lim_lo'].numpy(), cks[0]['lim_hi'].numpy())
    print(f'Checkpoints ({len(cks)}):'); [print(f"   {r}  md5={md5(r)[:12]}  ancho={c['cfg']['ancho']}  reloj={c['cfg']['reloj']}  semilla={c.get('semilla', '?')}") for r, c in zip(rutas, cks)]
    ok(len(set(md5(r) for r in rutas)) == len(rutas) or len(rutas) == 1, 'los checkpoints son distintos entre sí')
    ok(bool((V[:, 0] >= 0).all() and (V[:, 0] <= 100).all()), f'RH en % dentro de 0–100 (mín {V[:, 0].min():.2f}, máx {V[:, 0].max():.2f})')
    for k, v in enumerate(VARS): ok(bool((V[:, k] >= lo[k] - 1e-3).all() and (V[:, k] <= hi[k] + 1e-3).all()), f'{v} dentro del rango del WRF de entrenamiento [{lo[k]:.2f}, {hi[k]:.2f}] (mín {V[:, k].min():.2f}, máx {V[:, k].max():.2f})')
    cl = cks[0]['clim'].numpy().mean((0, 1, 2)); sd = cks[0]['asd'].numpy()
    ok(bool((np.abs(V.mean(0) - cl) < 2 * sd).all()), 'medias por columna compatibles con la climatología del WRF (unidades: RH %, T K, U y V m/s): ' + ', '.join(f'{v} {V[:, k].mean():.2f} (clim {cl[k]:.2f})' for k, v in enumerate(VARS)))
    # 1) recargar reproduce; 2) causalidad; 3) regeneración con la receta de la v2
    vent = list(cks[0]['cfg']['ventana']); n = 200
    P1 = np.mean([predecir(c, X[:n], tt[:n], recortar=False) for c in cks], 0); P2 = np.mean([predecir(cargar_cnn(r), X[:n], tt[:n], recortar=False) for r in rutas], 0)
    ok(np.array_equal(P1, P2), f'recargar los checkpoints reproduce las predicciones del promedio (200 horas, diferencia {np.abs(P1 - P2).max():.1e})')
    t = '2024072012'; i = pos[t]; sl = slice(i - 60, i + 30); prom = lambda Xs: np.clip(np.mean([predecir(c, Xs[sl], tt[sl], recortar=False) for c in cks], 0), lo, hi)[60]
    base = prom(X); rng = np.random.RandomState(0); Xm = X.copy()
    for j in range(i - 60, i + 30):
        if (j - i) not in vent: Xm[j] += rng.normal(0, 50, Xm[j].shape).astype(np.float32)
    alt = prom(Xm); ok(np.array_equal(base, alt), f'alterar el GFS de las {90 - len(vent)} horas fuera de la ventana {vent} no cambia la hora t (diferencia {np.abs(base - alt).max():.1e})')
    Xd = X.copy(); Xd[i - 1] += 5.0; din = prom(Xd); ok(np.abs(din - base).max() > 1e-3, f'control: alterar t−1, que sí está en la ventana, cambia la salida (diferencia máxima {np.abs(din - base).max():.3f})')
    suma = None
    for c in cks: P_ = predecir(c, X, tt, recortar=False); suma = P_ if suma is None else suma + P_
    P = np.clip(suma / len(cks), lo, hi).astype(np.float32); q = sub['id'].str.split('_', expand=True); ti, r_, c_ = q[0].map(pos).values, q[1].astype(int).values, q[2].astype(int).values
    dif = max(np.abs(P[ti, r_, c_, k] - sub[v].values).max() for k, v in enumerate(VARS)); ok(dif < 6e-4, f'el CSV coincide con el promedio de las salidas de los {len(cks)} checkpoints recortado una vez (diferencia máxima {dif:.1e}, redondeo a 3 decimales)')
if a.referencia:
    ref = pd.read_csv(a.referencia); ok(ref['id'].tolist() == sub['id'].tolist(), f'mismos IDs y orden que {a.referencia}'); ok(md5(a.referencia) != md5(a.csv), f'MD5 distinto del envío de referencia ({md5(a.referencia)[:12]} frente a {md5(a.csv)[:12]})')
    d = sub[VARS].to_numpy(np.float64) - ref[VARS].to_numpy(np.float64); print('   frente a la referencia: RMS de la diferencia por variable ' + ', '.join(f'{v} {np.sqrt((d[:, k] ** 2).mean()):.3f}' for k, v in enumerate(VARS)) + ' · correlación ' + ', '.join(f'{v} {np.corrcoef(sub[v], ref[v])[0, 1]:.4f}' for v in VARS))
print('\nVERIFICACIÓN COMPLETA: todo OK.' if not fallos else f'\nHAY {len(fallos)} FALLO(S): {fallos}'); print(f'md5 {md5(a.csv)}'); sys.exit(1 if fallos else 0)
