"""Phase v15 Production Full-Data (100% train) Multi-Seed Training of Validated Winners.

Trains ONLY families strictly validated on BOTH dev and hold OOFs (passed via --fams or default list).
100% resumable: skips checkpoints already saved in models/v4/.
"""
import argparse
import gc
import os
import sys
import torch

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, 'train'))

from train.v4.train_fullday3d_v15 import train_fullday3d
from train.v4.train_specialists_v15 import train_specialist
from train.v4.train_thermo_dew_v6 import run_thermo_dew_v6
from train.v4.train_wind_flow_v6 import WindPhysicsLoss, build_wind_flow_net
from train.v4.trainer_base import prepare_frame_split_data, train_frame_model

DATA_DIR = os.path.join(RAIZ, 'data')
MODELS_DIR = os.path.join(RAIZ, 'models', 'v4')
OFFS = (-6, -3, -2, -1, 0, 1, 2, 3, 6)
OFFS_CAUSAL = (-6, -3, -2, -1, 0)

DEFAULT_SPECS = [
    ('thermo_spec_v9',    5),
    ('wind_spec_v9',      5),
    ('fd3d_wind_v9',      4),
    ('fd3d_thermo_v9',    4),
    ('dc_wind_spec_v9',   4),
    ('dc_thermo_spec_v9', 3),
    ('thermodew_v9',      5),
    ('windflow_v9',       4),
]


def _exists(fam, s):
    return os.path.exists(os.path.join(MODELS_DIR, f'{fam}_full_s{s}.pt'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fams', nargs='*', default=None, help='Subset of families to train')
    args = ap.parse_args()
    specs = DEFAULT_SPECS if not args.fams else [(f, n) for f, n in DEFAULT_SPECS if f in args.fams]
    os.makedirs(MODELS_DIR, exist_ok=True)

    b_v9 = None
    b_dc = None
    wind_crit = WindPhysicsLoss(var_weights=(0.25, 0.25, 0.25, 0.25), grad_w=0.04, spd_w=0.05)

    for fam, n_seeds in specs:
        missing = [s for s in range(n_seeds) if not _exists(fam, s)]
        if not missing:
            print(f'[skip] {fam}: all {n_seeds} full seeds already on disk', flush=True)
            continue
        print(f'\n==================== FULL TRAINING: {fam} (seeds {missing}) ====================', flush=True)

        if fam in ('thermo_spec_v9', 'wind_spec_v9', 'windflow_v9') and b_v9 is None:
            b_v9 = prepare_frame_split_data(
                split='full', offsets=OFFS, causal_mode=False, base_mode='xi',
                compact_feats=True, feat_version='v9', recency_half_life=None, data_dir=DATA_DIR,
            )
        if fam in ('dc_wind_spec_v9', 'dc_thermo_spec_v9') and b_dc is None:
            b_dc = prepare_frame_split_data(
                split='full', offsets=OFFS_CAUSAL, causal_mode=True, base_mode='clim',
                compact_feats=True, feat_version='v9', recency_half_life=None, data_dir=DATA_DIR,
            )

        for s in missing:
            if fam == 'thermo_spec_v9':
                train_specialist(
                    kind='thermo', split='full', seed=s, offsets=OFFS, feat_version='v9', base_mode='xi',
                    causal_mode=False, width=56, coarse_w=64, epochs=42, batch_size=32, lr=1.0e-3,
                    name=fam, save_oof=False, save_ckpt=True, bundle=b_v9, data_dir=DATA_DIR,
                )
            elif fam == 'wind_spec_v9':
                train_specialist(
                    kind='wind', split='full', seed=s, offsets=OFFS, feat_version='v9', base_mode='xi',
                    causal_mode=False, width=64, coarse_w=64, epochs=42, batch_size=32, lr=1.0e-3,
                    name=fam, save_oof=False, save_ckpt=True, bundle=b_v9, data_dir=DATA_DIR,
                )
            elif fam == 'fd3d_wind_v9':
                train_fullday3d(
                    target_mode='wind_only', split='full', seed=s, offsets=OFFS, feat_version='v9',
                    width=44, coarse_w=56, epochs=60, batch_days=1, lr=7.5e-4, ema_decay=0.992,
                    name=fam, save_oof=False, save_ckpt=True, data_dir=DATA_DIR,
                )
            elif fam == 'fd3d_thermo_v9':
                train_fullday3d(
                    target_mode='thermo_only', split='full', seed=s, offsets=OFFS, feat_version='v9',
                    width=44, coarse_w=56, epochs=60, batch_days=1, lr=7.5e-4, ema_decay=0.992,
                    name=fam, save_oof=False, save_ckpt=True, data_dir=DATA_DIR,
                )
            elif fam == 'dc_wind_spec_v9':
                train_specialist(
                    kind='wind', split='full', seed=s, offsets=OFFS_CAUSAL, feat_version='v9', base_mode='clim',
                    causal_mode=True, width=56, coarse_w=56, epochs=42, batch_size=32, lr=1.0e-3,
                    name=fam, save_oof=False, save_ckpt=True, bundle=b_dc, data_dir=DATA_DIR,
                )
            elif fam == 'dc_thermo_spec_v9':
                train_specialist(
                    kind='thermo', split='full', seed=s, offsets=OFFS_CAUSAL, feat_version='v9', base_mode='clim',
                    causal_mode=True, width=56, coarse_w=56, epochs=42, batch_size=32, lr=1.0e-3,
                    name=fam, save_oof=False, save_ckpt=True, bundle=b_dc, data_dir=DATA_DIR,
                )
            elif fam == 'thermodew_v9':
                run_thermo_dew_v6(
                    split='full', seed=s, offsets=OFFS, feat_version='v9', recency_half_life=None,
                    epochs=38, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09, ema_decay=0.99,
                    name=fam, save_oof=False, save_ckpt=True, data_dir=DATA_DIR,
                )
            elif fam == 'windflow_v9':
                mcfg_wf = dict(width=48, coarse_w=56, static_map_ch=8, drop_path=0.08, drop2d=0.12)
                train_frame_model(
                    build_wind_flow_net, 'WindFlowNet', mcfg_wf, b_v9, split='full', seed=s,
                    offsets=OFFS, causal_mode=False, base_mode='xi',
                    epochs=40, batch_size=16, lr=9e-4, wd=8e-2, noise_std=0.09, ema_decay=0.99,
                    name=fam, save_oof=False, save_ckpt=True, use_amp=True, custom_crit=wind_crit,
                )
            gc.collect()
            torch.cuda.empty_cache()

    print('\n=== ALL REQUESTED v15 FULL TRAINING COMPLETE ===', flush=True)


if __name__ == '__main__':
    main()
