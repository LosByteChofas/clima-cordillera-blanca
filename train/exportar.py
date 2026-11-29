"""Convierte un checkpoint de entrenamiento (cnn_entrenar.py) al formato de inferencia (solo tensores y datos simples).
    python entrenamiento/exportar.py entrenamiento/out/NOMBRE_final_s0.pt pesos/modelo_cnn.pt"""
import sys, torch
def exportar(origen, destino, descripcion=''):
    ck = torch.load(origen, weights_only=False); k = ck['constantes']; cfg = {n: v for n, v in ck['cfg'].items()}
    cfg['ventana'] = [int(o) for o in cfg['ventana']]
    d = dict(cfg=cfg, estado={n: v for n, v in ck['estado'].items() if not n.startswith('ema_red.')}, mu_x=k['mu'], sd_x=k['sd'], clim=k['clim'], asd=k['asd'], lim_lo=k['lo'], lim_hi=k['hi'], semilla=int(ck['semilla']),
             entrena_antes_de=str(ck.get('entrena_antes_de', 'todo train (2935 h)')), descripcion=descripcion)
    torch.save(d, destino); torch.load(destino, weights_only=True); return d
if __name__ == '__main__': exportar(sys.argv[1], sys.argv[2]); print('exportado', sys.argv[2])
