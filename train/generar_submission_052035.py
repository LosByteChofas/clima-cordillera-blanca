"""Script reproducible completo para generar el submission récord (0.52035):
Fusión de v5+ (58 modelos: resunet + convnext + uno + stday + flatdil + 24-CNN + swinspec + spec00)
con el ensamble de 4 familias (12-CNN + PhysAttenNet + SynopticFiLMNet + SpectralFNO-12ep + v3).

Uso (desde la raíz del repositorio):
    python train/generar_submission_052035.py
"""
import glob
import hashlib
import os
import sys
import zipfile
import numpy as np
import pandas as pd
import torch

TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(TRAIN_DIR)
sys.path.insert(0, RAIZ)
sys.path.insert(0, TRAIN_DIR)

from train.cnn_inferencia import cargar_cnn, predecir, constantes_comunes, ordenar_checkpoints, VARS
from train.modelo_v3 import cargar_modelo, predecir_desde_gfs
from train.phys_atten_3km import PhysAttenNet, build_static_tensors as build_st_phys, ventanas
from train.synoptic_film_3km import SynopticFiLMNet, build_static_tensors as build_st_syn
from train.spectral_fno_3km import SpectralSynopticNet, build_static_tensors as build_st_fno
from train.v4.generate_submission_v4 import generate_submission

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
DATA_DIR = os.path.join(RAIZ, 'data')
MODELS_DIR = os.path.join(RAIZ, 'models')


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
def _infer_net(cls, build_fn, ckpt_path, X_test, tt_test, st):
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
    # 1. Generar predicción base v5+ (58 modelos con SwinSpectralResUNet + spec00)
    v5p_csv = os.path.join(RAIZ, 'submission_v5_plus_tmp.csv')
    generate_submission(
        models_dir=os.path.join(MODELS_DIR, 'v4'),
        blend_json=os.path.join(TRAIN_DIR, 'v4', 'blend_config_v5_plus.json'),
        out_csv=v5p_csv,
        data_dir=DATA_DIR,
    )
    v5p = pd.read_csv(v5p_csv)

    # 2. Generar predicción del ensamble de 4 familias + v3
    te = np.load(os.path.join(DATA_DIR, 'test.npz'))
    st = np.load(os.path.join(DATA_DIR, 'static.npz'))
    X_test, tt_test = te['X'].astype(np.float32), te['times'].astype(str)

    # 12-CNN (primeras 12 semillas s0..s5 sc + onehot)
    pesos_cnn = sorted(
        [os.path.join(MODELS_DIR, 'ensamble', f'net_{r}_s{s}.pt') for r in ('sc', 'onehot') for s in range(6)]
    )
    cks = [cargar_cnn(r) for r in pesos_cnn]
    _, cks = ordenar_checkpoints(pesos_cnn, cks)
    lo_cnn, hi_cnn = constantes_comunes(cks, pesos_cnn)

    P_cnn12 = np.mean([predecir(c, X_test, tt_test, recortar=False) for c in cks], axis=0)
    P_v3 = predecir_desde_gfs(cargar_modelo(os.path.join(MODELS_DIR, 'modelo_v3.pt')), X_test, tt_test, st).astype(np.float32)
    P_phys = np.mean([_infer_net(PhysAttenNet, build_st_phys, p, X_test, tt_test, st) for p in sorted(glob.glob(os.path.join(MODELS_DIR, 'physatten_final_s*.pt')))], axis=0)
    P_syn = np.mean([_infer_net(SynopticFiLMNet, build_st_syn, p, X_test, tt_test, st) for p in sorted(glob.glob(os.path.join(MODELS_DIR, 'synfilm_final_s*.pt')))], axis=0)
    P_fno = np.mean([_infer_net(SpectralSynopticNet, build_st_fno, p, X_test, tt_test, st) for p in sorted(glob.glob(os.path.join(MODELS_DIR, 'fno_final_s*.pt')))], axis=0)

    w_cnn  = np.array([0.24, 0.20, 0.18, 0.20], dtype=np.float32).reshape(1, 1, 1, 4)
    w_phys = np.array([0.16, 0.26, 0.26, 0.24], dtype=np.float32).reshape(1, 1, 1, 4)
    w_syn  = np.array([0.22, 0.22, 0.18, 0.24], dtype=np.float32).reshape(1, 1, 1, 4)
    w_fno  = np.array([0.30, 0.24, 0.30, 0.24], dtype=np.float32).reshape(1, 1, 1, 4)
    w_v3   = np.array([0.08, 0.08, 0.08, 0.08], dtype=np.float32).reshape(1, 1, 1, 4)
    P_ours = np.clip(w_cnn * P_cnn12 + w_phys * P_phys + w_syn * P_syn + w_fno * P_fno + w_v3 * P_v3, lo_cnn, hi_cnn)

    pos = {k: i for i, k in enumerate(tt_test)}
    parts = v5p['id'].str.split('_', expand=True)
    ti, r, c = parts[0].map(pos).values, parts[1].astype(int).values, parts[2].astype(int).values
    P_ours_rows = P_ours[ti, r, c, :]

    # 3. Fusión final 0.52035 (95/5 en 00 UTC, 80/20 en 03-21 UTC)
    hrs = v5p['id'].str.slice(8, 10).astype(int).values
    w_v5 = np.where((hrs == 0)[:, None], 0.95, 0.80)
    arr = w_v5 * v5p[VARS].to_numpy(np.float64) + (1.0 - w_v5) * P_ours_rows

    sub = pd.DataFrame({'id': v5p['id']})
    for k, v in enumerate(VARS):
        sub[v] = np.round(arr[:, k], 3)

    out_csv = os.path.join(RAIZ, 'submission.csv')
    out_zip = os.path.join(RAIZ, 'submission.zip')
    sub.to_csv(out_csv, index=False)
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_csv, arcname='submission.csv')
    if os.path.exists(v5p_csv):
        os.remove(v5p_csv)

    print(f'OK: {out_csv} (md5={hashlib.md5(open(out_csv, "rb").read()).hexdigest()[:12]})')


if __name__ == '__main__':
    main()
