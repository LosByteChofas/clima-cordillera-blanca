"""Generación reproducible del submission final ganador (24 modelos, 4 familias + v3).

Uso (desde la raíz del repositorio):
    python train/generar_submission_final.py
"""
import glob, hashlib, os, sys
import numpy as np
import pandas as pd
import torch

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(TRAIN_DIR)
sys.path.insert(0, TRAIN_DIR)

from cnn_inferencia import cargar_cnn, predecir, constantes_comunes, ordenar_checkpoints, VARS
from modelo_final import cargar_modelo, predecir_desde_gfs
from phys_atten_3km import PhysAttenNet, build_static_tensors as build_st_phys, ventanas
from synoptic_film_3km import SynopticFiLMNet, build_static_tensors as build_st_syn
from spectral_fno_3km import SpectralSynopticNet, build_static_tensors as build_st_fno

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
DATOS = os.path.join(RAIZ, 'data')
MODELS = os.path.join(RAIZ, 'models')


def _unpack_state(ck):
    st = ck['estado']
    if not ck.get('fp16'):
        return st
    out = {}
    for k, v in st.items():
        if v.ndim > 0 and v.shape[-1] == 2 and ('spec.w1' in k or 'spec.w2' in k):
            out[k] = torch.view_as_complex(v.float().contiguous())
        elif v.is_floating_point():
            out[k] = v.float()
        else:
            out[k] = v
    return out


@torch.inference_mode()
def infer_net(cls, build_fn, ckpt_path, X_test, tt_test, st):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=True)
    grid, topo, slopes = build_fn(st)
    kw = {'width': ck['width'], 'drop': 0.0}
    if 'syn_dim' in ck:
        kw['syn_dim'] = ck['syn_dim']
    net = cls(grid, topo, slopes, **kw).to(dev)
    net.load_state_dict(_unpack_state(ck))
    net.eval()

    ind_test, hs_test, _ = ventanas(tt_test)
    out = []
    for i in range(0, len(X_test), 64):
        b = np.arange(i, min(i + 64, len(X_test)))
        xb = torch.as_tensor(X_test[ind_test[b]], dtype=torch.float32, device=dev)
        hb = torch.as_tensor(hs_test[b], dtype=torch.long, device=dev)
        out.append(net(xb, hb).cpu().numpy())
    return np.concatenate(out)


def main():
    pesos_cnn = sorted(glob.glob(os.path.join(MODELS, 'ensamble', '*.pt')))
    peso_v3 = os.path.join(MODELS, 'modelo_v3.pt')
    pesos_phys = sorted(glob.glob(os.path.join(MODELS, 'physatten_final_s*.pt')))
    pesos_syn = sorted(glob.glob(os.path.join(MODELS, 'synfilm_final_s*.pt')))
    pesos_fno = sorted(glob.glob(os.path.join(MODELS, 'fno_final_s*.pt')))

    assert len(pesos_cnn) == 12
    assert len(pesos_phys) == 3 and len(pesos_syn) == 3 and len(pesos_fno) == 5

    te = np.load(os.path.join(DATOS, 'test.npz'))
    st = np.load(os.path.join(DATOS, 'static.npz'))
    X_test, tt_test = te['X'].astype(np.float32), te['times'].astype(str)

    cks = [cargar_cnn(r) for r in pesos_cnn]
    _, cks = ordenar_checkpoints(pesos_cnn, cks)
    lo_cnn, hi_cnn = constantes_comunes(cks, pesos_cnn)

    P_cnn12 = np.mean([predecir(c, X_test, tt_test, recortar=False) for c in cks], axis=0)
    P_v3 = predecir_desde_gfs(cargar_modelo(peso_v3), X_test, tt_test, st).astype(np.float32)
    P_phys = np.mean([infer_net(PhysAttenNet, build_st_phys, p, X_test, tt_test, st) for p in pesos_phys], axis=0)
    P_syn = np.mean([infer_net(SynopticFiLMNet, build_st_syn, p, X_test, tt_test, st) for p in pesos_syn], axis=0)
    P_fno = np.mean([infer_net(SpectralSynopticNet, build_st_fno, p, X_test, tt_test, st) for p in pesos_fno], axis=0)

    w_cnn  = np.array([0.24, 0.20, 0.18, 0.20], dtype=np.float32).reshape(1, 1, 1, 4)
    w_phys = np.array([0.16, 0.26, 0.26, 0.24], dtype=np.float32).reshape(1, 1, 1, 4)
    w_syn  = np.array([0.22, 0.22, 0.18, 0.24], dtype=np.float32).reshape(1, 1, 1, 4)
    w_fno  = np.array([0.30, 0.24, 0.30, 0.24], dtype=np.float32).reshape(1, 1, 1, 4)
    w_v3   = np.array([0.08, 0.08, 0.08, 0.08], dtype=np.float32).reshape(1, 1, 1, 4)

    P_blend = w_cnn * P_cnn12 + w_phys * P_phys + w_syn * P_syn + w_fno * P_fno + w_v3 * P_v3
    P_final = np.clip(P_blend, lo_cnn, hi_cnn).astype(np.float32)

    pos = {k: i for i, k in enumerate(tt_test)}
    sample_df = pd.read_csv(os.path.join(DATOS, 'sample_submission.csv'))
    ids = sample_df['id']
    p_split = ids.str.split('_', expand=True)
    ti, r, c = p_split[0].map(pos).values, p_split[1].astype(int).values, p_split[2].astype(int).values

    sub = pd.DataFrame({'id': ids})
    for k_idx, v_nom in enumerate(VARS):
        sub[v_nom] = P_final[ti, r, c, k_idx].round(3)

    csv_path = os.path.join(RAIZ, 'submission.csv')
    sub.to_csv(csv_path, index=False)
    print(f'OK: {csv_path} ({len(sub)} filas, md5={hashlib.md5(open(csv_path, "rb").read()).hexdigest()[:12]})')


if __name__ == '__main__':
    main()
