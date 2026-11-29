"""Step 2: Record local OOF control baselines (team w128 CNN + Ridge physical baselines) on dev & hold."""
import json
import os
import subprocess
import sys
import time
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import (
    assemble_features_for_split,
    build_static_features,
    eval_to_log_row,
    evaluate_predictions,
    fit_predict_ridge_baseline,
    format_eval,
    get_split_masks,
    load_raw_data,
    log_experiment,
    predict_ridge_from_state,
)

OOF_DIR = os.path.join(AQUI, 'oof')
CTRL_OUT = os.path.join(AQUI, 'ctrl_out')
LOG_CSV = os.path.join(AQUI, 'experiment_log.csv')
os.makedirs(OOF_DIR, exist_ok=True)
os.makedirs(CTRL_OUT, exist_ok=True)


def run_ridge_controls(X_tr, Y_tr, ts_tr, st, sfeat):
    t0 = time.time()
    feats_ev = assemble_features_for_split(X_tr, ts_tr, sfeat, st, limite=None)
    for split in ('dev', 'hold'):
        tr_m, va_m, lim = get_split_masks(ts_tr, split)
        feats_tr = assemble_features_for_split(X_tr, ts_tr, sfeat, st, limite=lim)
        for resid in (False, True):
            t1 = time.time()
            _, state = fit_predict_ridge_baseline(feats_tr, Y_tr, tr_m, {}, lam=40.0, residual_over_xi=resid)
            pred = predict_ridge_from_state(feats_ev, va_m, state)
            name = 'Ridge_resid' if resid else 'Ridge_direct'
            res = evaluate_predictions(pred, Y_tr[va_m], ts_tr[va_m], label=f'{name}_{split}')
            dt = time.time() - t1
            print(format_eval(res))
            log_experiment(LOG_CSV, eval_to_log_row(res, split, dt, f'lam=40, resid={resid}'))
            if resid:
                np.save(os.path.join(OOF_DIR, f'ridge_resid_{split}.npy'), pred.astype(np.float32))
    print(f'Ridge controls done in {time.time() - t0:.1f}s')


def run_w128_cnn_control(Y_tr, ts_tr):
    py = sys.executable
    cnn_script = os.path.join(RAIZ, 'train', 'cnn_entrenar.py')
    configs = [
        ('sc', 0),
        ('sc', 1),
        ('onehot', 0),
        ('onehot', 1),
    ]
    for split in ('dev', 'hold'):
        _, va_m, _ = get_split_masks(ts_tr, split)
        preds = []
        lo = hi = None
        t0 = time.time()
        for reloj, seed in configs:
            nombre = f'ctrl_w128_{reloj}'
            npz_path = os.path.join(CTRL_OUT, f'{nombre}_{split}_s{seed}.npz')
            if not os.path.exists(npz_path):
                cfg = json.dumps({'ancho': 128, 'reloj': reloj})
                cmd = [
                    py, cnn_script,
                    '--nombre', nombre,
                    '--bloque', split,
                    '--semilla', str(seed),
                    '--cfg', cfg,
                    '--datos', os.path.join(RAIZ, 'data'),
                    '--salida', CTRL_OUT,
                ]
                print(f'Running {" ".join(cmd[-8:])}...', flush=True)
                subprocess.run(cmd, check=True)
            with np.load(npz_path) as z:
                preds.append(z['pred'].astype(np.float32))
                lo, hi = z['lo'], z['hi']
        ens = np.clip(np.mean(preds, axis=0), lo, hi).astype(np.float32)
        res = evaluate_predictions(ens, Y_tr[va_m], ts_tr[va_m], label=f'Ctrl_w128_4seeds_{split}')
        dt = time.time() - t0
        print(format_eval(res))
        log_experiment(LOG_CSV, eval_to_log_row(res, split, dt, 'cnn_entrenar ancho=128 sc+onehot s0..s1'))
        np.save(os.path.join(OOF_DIR, f'ctrl_w128_{split}.npy'), ens)


if __name__ == '__main__':
    X_tr, Y_tr, ts_tr, _, _, st = load_raw_data(os.path.join(RAIZ, 'data'))
    sfeat = build_static_features(st)
    run_ridge_controls(X_tr, Y_tr, ts_tr, st, sfeat)
    run_w128_cnn_control(Y_tr, ts_tr)
