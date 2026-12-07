"""Train all full checkpoints (100% of Feb-Jun train.npz) for the v10 Multi-Paradigm cohort:
- fullday_td_v8 (5 seeds, 24h Transformer + Td->RH + dt loss)
- fullday_v8    (5 seeds, 24h Transformer + dt loss)
- thermodew_v8  (5 seeds, v8_cross Td->RH)
- convnext_v8   (5 seeds, v8_cross ConvNeXt + WindPhysicsLoss)
- uno_v8        (5 seeds, v8_cross Fourier SpectralUNO)
- resunet_v8    (5 seeds, v8_cross PhysResUNet)
- topomesh_v8   (3 seeds, v8_cross Multi-Scale Directed Terrain GNN + WindPhysicsLoss)

Resumable: skips any checkpoint already present in models/v4/.
"""
import argparse
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.train_convnext_unet import build_convnext_unet
from train.v4.train_fullday_v8 import run_fullday_v8
from train.v4.train_resunet import build_resunet
from train.v4.train_spectral_uno import build_spectral_uno
from train.v4.train_thermo_dew_v6 import run_thermo_dew_v6
from train.v4.train_topomesh_gnn import build_topomesh_gnn
from train.v4.train_wind_flow_v6 import WindPhysicsLoss
from train.v4.trainer_base import prepare_frame_split_data, train_frame_model

DATA_DIR = os.path.join(RAIZ, 'data')
MODELS_DIR = os.path.join(RAIZ, 'models', 'v4')


def _ckpt_exists(name, seed):
    return os.path.exists(os.path.join(MODELS_DIR, f'{name}_full_s{seed}.pt'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['fast', 'gnn', 'all'])
    ap.add_argument('--seeds_fast', default='0,1,2,3,4')
    ap.add_argument('--seeds_gnn', default='0,1,2')
    args = ap.parse_args()

    seeds_fast = [int(x) for x in args.seeds_fast.split(',') if x.strip()]
    seeds_gnn = [int(x) for x in args.seeds_gnn.split(',') if x.strip()]
    offs = (-6, -3, -2, -1, 0, 1, 2, 3, 6)
    wind_crit = WindPhysicsLoss(var_weights=(0.25, 0.25, 0.25, 0.25), grad_w=0.04, spd_w=0.05)

    if args.stage in ('fast', 'all'):
        # 1) FullDayPhysNet v8 (Td->RH & direct)
        for name, use_td in (('fullday_td_v8', True), ('fullday_v8', False)):
            print(f'\n=== FULL Training: {name} ===', flush=True)
            for s in seeds_fast:
                if _ckpt_exists(name, s):
                    print(f'  [skip] {name}_full_s{s}.pt exists', flush=True)
                    continue
                run_fullday_v8(
                    split='full', seed=s, feat_version='v8_cross', use_td_head=use_td,
                    w_dt=0.10, w_speed=0.05, width=36, epochs=40,
                    name=name, save_ckpt=True, data_dir=DATA_DIR,
                )

        # 2) Shared v8_cross full frame bundle for resunet_v8, convnext_v8, uno_v8
        need_frame = any(
            not _ckpt_exists(fam, s)
            for fam in ('convnext_v8', 'uno_v8', 'resunet_v8')
            for s in seeds_fast
        )
        if need_frame:
            print('\n=== Preparing v8_cross FULL frame bundle ===', flush=True)
            bundle = prepare_frame_split_data(
                split='full', offsets=offs, causal_mode=False, base_mode='xi',
                compact_feats=True, feat_version='v8_cross', recency_half_life=None,
                data_dir=DATA_DIR,
            )

            mcfg_cnx = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.12, use_attn=False, use_syn_cond=False, dual_head=True)
            for s in seeds_fast:
                if not _ckpt_exists('convnext_v8', s):
                    train_frame_model(
                        build_convnext_unet, 'ConvNeXtUNet', mcfg_cnx, bundle, split='full', seed=s,
                        offsets=offs, base_mode='xi', loss_kind='metric', mse_mix=0.0,
                        epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09,
                        name='convnext_v8', save_ckpt=True, use_amp=True, custom_crit=wind_crit,
                        notes='FULL v8_cross ConvNeXtUNet + WindPhysicsLoss',
                    )

            mcfg_uno = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.12, use_syn_cond=False, dual_head=True)
            for s in seeds_fast:
                if not _ckpt_exists('uno_v8', s):
                    train_frame_model(
                        build_spectral_uno, 'SpectralUNO', mcfg_uno, bundle, split='full', seed=s,
                        offsets=offs, base_mode='xi', loss_kind='metric', mse_mix=0.0,
                        epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09,
                        name='uno_v8', save_ckpt=True, use_amp=True, notes='FULL v8_cross SpectralUNO',
                    )

            mcfg_res = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.14, use_syn_cond=False, dual_head=True, use_attn=False)
            for s in seeds_fast:
                if not _ckpt_exists('resunet_v8', s):
                    train_frame_model(
                        build_resunet, 'PhysResUNet', mcfg_res, bundle, split='full', seed=s,
                        offsets=offs, base_mode='xi', loss_kind='metric', mse_mix=0.0,
                        epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09,
                        name='resunet_v8', save_ckpt=True, use_amp=True, notes='FULL v8_cross PhysResUNet',
                    )

        # 3) ThermoDewNet v8
        print('\n=== FULL Training: thermodew_v8 ===', flush=True)
        for s in seeds_fast:
            if _ckpt_exists('thermodew_v8', s):
                print(f'  [skip] thermodew_v8_full_s{s}.pt exists', flush=True)
                continue
            run_thermo_dew_v6(
                split='full', seed=s, offsets=offs, feat_version='v8_cross',
                recency_half_life=None, epochs=30, batch_size=32, lr=1.2e-3,
                wd=8e-2, noise_std=0.09, name='thermodew_v8', save_ckpt=True, data_dir=DATA_DIR,
            )

    if args.stage in ('gnn', 'all'):
        print('\n=== FULL Training: topomesh_v8 (GNN) ===', flush=True)
        if not all(_ckpt_exists('topomesh_v8', s) for s in seeds_gnn):
            bundle = prepare_frame_split_data(
                split='full', offsets=offs, causal_mode=False, base_mode='xi',
                compact_feats=True, feat_version='v8_cross', recency_half_life=None,
                data_dir=DATA_DIR,
            )
            mcfg_gnn = dict(width=48, coarse_w=48, edge_dim=24, n_layers=4, static_map_ch=8, drop_path=0.08, drop2d=0.10, dual_head=True)
            for s in seeds_gnn:
                if _ckpt_exists('topomesh_v8', s):
                    print(f'  [skip] topomesh_v8_full_s{s}.pt exists', flush=True)
                    continue
                train_frame_model(
                    build_topomesh_gnn, 'TopoMeshGNN', mcfg_gnn, bundle, split='full', seed=s,
                    offsets=offs, base_mode='xi', loss_kind='metric', mse_mix=0.0,
                    epochs=25, batch_size=24, lr=1.3e-3, wd=8e-2, noise_std=0.09,
                    name='topomesh_v8', save_ckpt=True, use_amp=True, custom_crit=wind_crit,
                    notes='FULL v8_cross TopoMeshGNN L=4 w=48',
                )

    print('\n=== ALL v10 FULL CHECKPOINTS COMPLETE ===', flush=True)


if __name__ == '__main__':
    main()
