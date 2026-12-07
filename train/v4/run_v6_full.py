"""Train final full-data (100% train.npz) checkpoints for all v6 families into models/v4/."""
import argparse
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.train_00utc_specialist import run_00utc_specialist
from train.v4.train_convnext_unet import build_convnext_unet
from train.v4.train_resunet import build_resunet
from train.v4.train_spectral_uno import build_spectral_uno
from train.v4.train_thermo_dew_v6 import run_thermo_dew_v6
from train.v4.train_wind_flow_v6 import WindPhysicsLoss, build_wind_flow_net
from train.v4.trainer_base import prepare_frame_split_data, train_frame_model

DATA_DIR = os.path.join(RAIZ, 'data')
CKPT_DIR = os.path.join(RAIZ, 'models', 'v4')


def _exists(fam, s):
    return os.path.exists(os.path.join(CKPT_DIR, f'{fam}_full_s{s}.pt'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--seeds_wf', type=int, default=4)
    args = ap.parse_args()
    os.makedirs(CKPT_DIR, exist_ok=True)

    # 1. spec00_v6
    for s in range(args.seeds):
        if _exists('spec00_v6', s):
            print(f'[skip] spec00_v6 full s{s}', flush=True)
            continue
        run_00utc_specialist(
            split='full', seed=s, offsets=(-3, -2, -1, 0, 1, 2, 3),
            base_mode='ridge', epochs=80, name='spec00_v6', save_ckpt=True, data_dir=DATA_DIR,
        )

    # 2. Bundle recency=60d (resunet_v6, windflow_v6)
    need_60 = any(not _exists('resunet_v6', s) for s in range(args.seeds)) or any(not _exists('windflow_v6', s) for s in range(args.seeds_wf))
    b60 = prepare_frame_split_data(
        split='full', base_mode='xi', compact_feats=True, feat_version='v6',
        recency_half_life=60.0, data_dir=DATA_DIR,
    ) if need_60 else None

    mcfg_res = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.14, use_syn_cond=False, dual_head=True, use_attn=False)
    for s in range(args.seeds):
        if _exists('resunet_v6', s):
            print(f'[skip] resunet_v6 full s{s}', flush=True)
            continue
        train_frame_model(
            build_resunet, 'PhysResUNet', mcfg_res, b60,
            split='full', seed=s, base_mode='xi', loss_kind='metric', mse_mix=0.0,
            epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09, ema_decay=0.99,
            name='resunet_v6', save_ckpt=True, use_amp=False, notes='v6 full resunet rec60',
        )

    mcfg_wf = dict(width=40, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.12)
    crit_wf = WindPhysicsLoss(var_weights=(0.20, 0.22, 0.29, 0.29), grad_w=0.05, spd_w=0.05)
    for s in range(args.seeds_wf):
        if _exists('windflow_v6', s):
            print(f'[skip] windflow_v6 full s{s}', flush=True)
            continue
        train_frame_model(
            build_wind_flow_net, 'WindFlowNet', mcfg_wf, b60,
            split='full', seed=s, base_mode='xi', loss_kind='metric', mse_mix=0.0,
            epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09, ema_decay=0.99,
            name='windflow_v6', save_ckpt=True, use_amp=False, custom_crit=crit_wf, notes='v6 full windflow rec60',
        )

    # 3. Bundle recency=90d (convnext_v6, uno_v6)
    need_90 = any(not _exists(f, s) for f in ('convnext_v6', 'uno_v6') for s in range(args.seeds))
    b90 = prepare_frame_split_data(
        split='full', base_mode='xi', compact_feats=True, feat_version='v6',
        recency_half_life=90.0, data_dir=DATA_DIR,
    ) if need_90 else None

    mcfg_cnx = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.14, use_syn_cond=False, dual_head=True, use_attn=False)
    for s in range(args.seeds):
        if _exists('convnext_v6', s):
            print(f'[skip] convnext_v6 full s{s}', flush=True)
            continue
        train_frame_model(
            build_convnext_unet, 'ConvNeXtUNet', mcfg_cnx, b90,
            split='full', seed=s, base_mode='xi', loss_kind='metric', mse_mix=0.0,
            epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09, ema_decay=0.99,
            name='convnext_v6', save_ckpt=True, use_amp=False, notes='v6 full convnext rec90',
        )

    mcfg_uno = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.14, use_syn_cond=False, dual_head=True)
    for s in range(args.seeds):
        if _exists('uno_v6', s):
            print(f'[skip] uno_v6 full s{s}', flush=True)
            continue
        train_frame_model(
            build_spectral_uno, 'SpectralUNO', mcfg_uno, b90,
            split='full', seed=s, base_mode='xi', loss_kind='metric', mse_mix=0.0,
            epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09, ema_decay=0.99,
            name='uno_v6', save_ckpt=True, use_amp=False, notes='v6 full uno rec90',
        )

    # 4. thermodew_v6
    for s in range(args.seeds):
        if _exists('thermodew_v6', s):
            print(f'[skip] thermodew_v6 full s{s}', flush=True)
            continue
        run_thermo_dew_v6(
            split='full', seed=s, feat_version='v6', recency_half_life=60.0,
            save_ckpt=True, data_dir=DATA_DIR,
        )


if __name__ == '__main__':
    main()
