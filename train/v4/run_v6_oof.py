"""Train multi-seed OOF predictions (dev & hold) for all v6 families (resumable)."""
import argparse
import glob
import os
import sys
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import eval_to_log_row, evaluate_predictions, format_eval, get_split_masks, load_raw_data, log_experiment
from train.v4.train_00utc_specialist import run_00utc_specialist
from train.v4.train_convnext_unet import build_convnext_unet
from train.v4.train_resunet import build_resunet
from train.v4.train_spectral_uno import build_spectral_uno
from train.v4.train_thermo_dew_v6 import run_thermo_dew_v6
from train.v4.train_wind_flow_v6 import WindPhysicsLoss, build_wind_flow_net
from train.v4.trainer_base import prepare_frame_split_data, train_frame_model

DATA_DIR = os.path.join(RAIZ, 'data')
OOF_DIR = os.path.join(AQUI, 'oof')
LOG_CSV = os.path.join(AQUI, 'experiment_log.csv')


def _oof_exists(fam, split, seed, is_00=False):
    nm = f'{fam}_00_{split}_s{seed}.npy' if is_00 else f'{fam}_{split}_s{seed}.npy'
    return os.path.exists(os.path.join(OOF_DIR, nm))


def _log_family_ens(fam, split, Y_tr, ts_tr):
    tr_m, va_m, _ = get_split_masks(ts_tr, split)
    lo, hi = Y_tr[tr_m].min(axis=(0, 1, 2)), Y_tr[tr_m].max(axis=(0, 1, 2))
    paths = sorted(glob.glob(os.path.join(OOF_DIR, f'{fam}_{split}_s*.npy')))
    if not paths:
        return
    ens = np.clip(np.mean([np.load(p).astype(np.float64) for p in paths], axis=0), lo, hi).astype(np.float32)
    res = evaluate_predictions(ens, Y_tr[va_m], ts_tr[va_m], label=f'{fam}_ens{len(paths)}_{split}')
    print('>>> ' + format_eval(res), flush=True)
    log_experiment(LOG_CSV, eval_to_log_row(res, split, 0.0, f'{len(paths)}-seed v6 family ensemble'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--splits', default='dev,hold')
    args = ap.parse_args()

    splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    _, Y_tr, ts_tr, _, _, _ = load_raw_data(DATA_DIR)

    # 1. spec00_v6 (00 UTC specialist with Ridge)
    for sp in splits:
        for s in range(args.seeds):
            if _oof_exists('spec00_v6', sp, s, is_00=True):
                print(f'[skip] spec00_v6 {sp} s{s}', flush=True)
                continue
            run_00utc_specialist(
                split=sp, seed=s, offsets=(-3, -2, -1, 0, 1, 2, 3),
                base_mode='ridge', epochs=80, name='spec00_v6', save_oof=True, data_dir=DATA_DIR,
            )

    # 2. Frame v6 models (recency_half_life=60d and 90d)
    for sp in splits:
        # Prepare bundles only if needed
        need_60 = any(
            not _oof_exists(f, sp, s)
            for f in ('resunet_v6', 'windflow_v6')
            for s in range(args.seeds)
        )
        b60 = prepare_frame_split_data(
            split=sp, base_mode='xi', compact_feats=True, feat_version='v6',
            recency_half_life=60.0, data_dir=DATA_DIR,
        ) if need_60 else None

        need_90 = any(
            not _oof_exists(f, sp, s)
            for f in ('convnext_v6', 'uno_v6')
            for s in range(args.seeds)
        )
        b90 = prepare_frame_split_data(
            split=sp, base_mode='xi', compact_feats=True, feat_version='v6',
            recency_half_life=90.0, data_dir=DATA_DIR,
        ) if need_90 else None

        # resunet_v6
        mcfg_res = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.14, use_syn_cond=False, dual_head=True, use_attn=False)
        for s in range(args.seeds):
            # Reuse resunet_v6inst_rec60 s0 if present
            alt = os.path.join(OOF_DIR, f'resunet_v6inst_rec60_{sp}_s{s}.npy')
            dst = os.path.join(OOF_DIR, f'resunet_v6_{sp}_s{s}.npy')
            if not os.path.exists(dst) and os.path.exists(alt):
                np.save(dst, np.load(alt))
                print(f'[reuse] {alt} -> {dst}', flush=True)
                continue
            if _oof_exists('resunet_v6', sp, s):
                print(f'[skip] resunet_v6 {sp} s{s}', flush=True)
                continue
            train_frame_model(
                build_resunet, 'PhysResUNet', mcfg_res, b60,
                split=sp, seed=s, base_mode='xi', loss_kind='metric', mse_mix=0.0,
                epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09, ema_decay=0.99,
                name='resunet_v6', save_oof=True, use_amp=False, notes='v6 resunet rec60',
            )
        _log_family_ens('resunet_v6', sp, Y_tr, ts_tr)

        # windflow_v6
        mcfg_wf = dict(width=40, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.12)
        crit_wf = WindPhysicsLoss(var_weights=(0.20, 0.22, 0.29, 0.29), grad_w=0.05, spd_w=0.05)
        for s in range(args.seeds):
            if _oof_exists('windflow_v6', sp, s):
                print(f'[skip] windflow_v6 {sp} s{s}', flush=True)
                continue
            train_frame_model(
                build_wind_flow_net, 'WindFlowNet', mcfg_wf, b60,
                split=sp, seed=s, base_mode='xi', loss_kind='metric', mse_mix=0.0,
                epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09, ema_decay=0.99,
                name='windflow_v6', save_oof=True, use_amp=False, custom_crit=crit_wf, notes='v6 windflow rec60',
            )
        _log_family_ens('windflow_v6', sp, Y_tr, ts_tr)

        # convnext_v6
        mcfg_cnx = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.14, use_syn_cond=False, dual_head=True, use_attn=False)
        for s in range(args.seeds):
            if _oof_exists('convnext_v6', sp, s):
                print(f'[skip] convnext_v6 {sp} s{s}', flush=True)
                continue
            train_frame_model(
                build_convnext_unet, 'ConvNeXtUNet', mcfg_cnx, b90,
                split=sp, seed=s, base_mode='xi', loss_kind='metric', mse_mix=0.0,
                epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09, ema_decay=0.99,
                name='convnext_v6', save_oof=True, use_amp=False, notes='v6 convnext rec90',
            )
        _log_family_ens('convnext_v6', sp, Y_tr, ts_tr)

        # uno_v6
        mcfg_uno = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.14, use_syn_cond=False, dual_head=True)
        for s in range(args.seeds):
            if _oof_exists('uno_v6', sp, s):
                print(f'[skip] uno_v6 {sp} s{s}', flush=True)
                continue
            train_frame_model(
                build_spectral_uno, 'SpectralUNO', mcfg_uno, b90,
                split=sp, seed=s, base_mode='xi', loss_kind='metric', mse_mix=0.0,
                epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09, ema_decay=0.99,
                name='uno_v6', save_oof=True, use_amp=False, notes='v6 uno rec90',
            )
        _log_family_ens('uno_v6', sp, Y_tr, ts_tr)

        # thermodew_v6
        for s in range(args.seeds):
            if _oof_exists('thermodew_v6', sp, s):
                print(f'[skip] thermodew_v6 {sp} s{s}', flush=True)
                continue
            run_thermo_dew_v6(
                split=sp, seed=s, feat_version='v6', recency_half_life=60.0,
                save_oof=True, data_dir=DATA_DIR,
            )
        _log_family_ens('thermodew_v6', sp, Y_tr, ts_tr)


if __name__ == '__main__':
    main()
