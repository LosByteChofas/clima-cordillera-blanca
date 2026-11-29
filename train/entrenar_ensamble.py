"""Entrena un ENSAMBLE de redes (por defecto ancho 128; 3 con reloj seno/coseno y 3 con reloj one-hot de 24 h, semillas 0, 1 y 2 por grupo, como el sistema de 6 redes de
la v2) con TODO train, exporta cada red a `pesos/ensamble/` y genera el CSV del promedio. Es la vía de varias redes; NO es una sola red.

    # Colab con GPU (unos minutos por red); en CPU de 2 núcleos cada red de ancho 128 tarda ≈ 36–55 min
    !python entrenamiento/entrenar_ensamble.py --datos data
    # solo el CSV (si las 6 redes ya están exportadas):
    !python generar_submission_cnn.py --datos data --pesos pesos/ensamble/net_*.pt --n_esperado 6 --salida submission_ensamble_w128_6redes.csv

Antes de entrenar comprueba con UN lote corto que el modelo y los datos están en la GPU (y se detiene si no hay GPU, salvo `--cpu`).
Es reanudable: cada red se exporta al terminar y, si ya está exportada, se salta; con `--salida` en Google Drive sobrevive a una desconexión de Colab.
`--incluir pesos/modelo_cnn.pt` añade la red individual ya entrenada (ancho 128, reloj sen/cos, semilla 0); no la incluyas si ya entrenas el reloj sen/cos con semilla 0."""
import argparse, json, os, subprocess, sys, time
AQUI = os.path.dirname(os.path.abspath(__file__)); RAIZ = os.path.dirname(AQUI); sys.path.insert(0, AQUI)
import torch
from exportar import exportar

ap = argparse.ArgumentParser()
ap.add_argument('--datos', default='data'); ap.add_argument('--ancho', type=int, default=128); ap.add_argument('--epocas', type=int, default=25)
ap.add_argument('--semillas', type=int, nargs='+', default=[0, 1, 2]); ap.add_argument('--relojes', nargs='+', default=['sc', 'onehot'])
ap.add_argument('--salida', default=os.path.join(RAIZ, 'pesos', 'ensamble')); ap.add_argument('--incluir', nargs='*', default=[])
ap.add_argument('--cpu', action='store_true'); ap.add_argument('--hilos', type=int, default=2); ap.add_argument('--csv', default=None); ap.add_argument('--sin_csv', action='store_true')
ap.add_argument('--sin_prueba', action='store_true', help='no hacer la comprobación de un lote en la GPU')
a = ap.parse_args(); os.makedirs(a.salida, exist_ok=True); t0 = time.time()
PLAN = [(reloj, s, os.path.join(a.salida, f'net_{reloj}_s{s}.pt')) for reloj in a.relojes for s in a.semillas]; nets = [d for _, _, d in PLAN]
faltan = [(r, s, d) for r, s, d in PLAN if not os.path.exists(d)]
print(f'Ensamble de {len(PLAN)} redes de ancho {a.ancho} en {a.salida}: {len(PLAN) - len(faltan)} ya exportadas, {len(faltan)} por entrenar' + (f' ({", ".join(f"{r} s{s}" for r, s, _ in faltan)})' if faltan else ''), flush=True)
if faltan and not a.cpu and not torch.cuda.is_available():
    raise SystemExit('No hay GPU disponible. En Colab: Entorno de ejecución > Cambiar tipo de entorno de ejecución > GPU (T4), vuelve a ejecutar; o pasa --cpu (≈ 36–55 min por red).')
PRUEBA = [sys.executable, os.path.join(AQUI, 'cnn_entrenar.py'), '--nombre', 'prueba', '--bloque', 'final', '--prueba_lote', '--datos', a.datos, '--salida', os.path.join(AQUI, 'out'), '--hilos', str(a.hilos)] + (['--cpu'] if a.cpu else [])
if faltan and not a.sin_prueba:
    print('Comprobación con un lote corto (modelo y datos en el dispositivo):', flush=True); subprocess.run(PRUEBA + ['--cfg', json.dumps(dict(ancho=a.ancho))], check=True)
for reloj, s, destino in faltan:
    nombre = f'w{a.ancho}{reloj}'; cfg = json.dumps(dict(ancho=a.ancho, reloj=reloj, epocas=a.epocas))
    cmd = [sys.executable, os.path.join(AQUI, 'cnn_entrenar.py'), '--nombre', nombre, '--bloque', 'final', '--semilla', str(s), '--cfg', cfg, '--datos', a.datos, '--salida', os.path.join(AQUI, 'out'), '--hilos', str(a.hilos)] + (['--cpu'] if a.cpu else [])
    print('>>', ' '.join(cmd), flush=True); subprocess.run(cmd, check=True)
    exportar(os.path.join(AQUI, 'out', f'{nombre}_final_s{s}.pt'), destino, f'ancho {a.ancho}, reloj {reloj}, semilla {s}, todo train'); print(f'   exportada {destino} · {time.time() - t0:.0f} s transcurridos', flush=True)   # se guarda al terminar cada red: si Colab se desconecta, al repetir se reanuda desde aquí
nets += list(a.incluir)
print('\nRedes del ensamble:', *nets, sep='\n  ')
if not a.sin_csv:
    csv = a.csv or f'submission_ensamble_w{a.ancho}_{len(nets)}redes.csv'
    subprocess.run([sys.executable, os.path.join(RAIZ, 'generar_submission_cnn.py'), '--datos', a.datos, '--pesos', *nets, '--n_esperado', str(len(nets)), '--salida', csv], check=True, cwd=RAIZ)
