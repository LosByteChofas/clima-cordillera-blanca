"""Orchestrator for v10 Multi-Paradigm OOF training on v8_cross physics (strict dev + hold).

Skips any OOF file already saved on disk so runs are cleanly resumable.
"""
import argparse
import os
import sys
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import evaluate_predictions, format_eval, get_split_masks, load_raw_data
from train.v4.train_convnext_unet import build_convnext_unet
from train.v4.train_fullday_v8 import run_fullday_v8
from train.v4.train_resunet import build_resunet
from train.v4.train_spectral_uno import build_spectral_uno
from train.v4.train_thermo_dew_v6 import run_thermo_dew_v6
from train.v4.train_topomesh_gnn import build_topomesh_gnn
from train.v4.train_wind_flow_v6 import WindPhysicsLoss
from train.v4.trainer_base import prepare_frame_split_data, train_frame_model

DATA_DIR = os.path.join(RAIZ, 'data')
OOF_DIR = os.path.join(AQUI, 'oof')


def _oof_exists(name, split, seed):
    return os.path.exists(os.path.join(OOF_DIR, f'{name}_{split}_s{seed}.npy'))


def _report_family(name, seeds, Y_tr, ts_tr):
    for sp in ('dev', 'hold'):
        paths = [os.path.join(OOF_DIR, f'{name}_{sp}_s{s}.npy') for s in seeds]
        if all(os.path.exists(p) for p in paths):
            _, va, _ = get_split_masks(ts_tr, sp)
            P = np.mean([np.load(p).astype(np.float64) for p in paths], axis=0)
            res = evaluate_predictions(P, Y_tr[va], ts_tr[va], label=f'{name}_ens{len(seeds)}_{sp}')
            print('>>> ' + format_eval(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='fast', choices=['fast', 'gnn', 'all'])
    ap.add_argument('--seeds', default='0,1,2')
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(',') if x.strip()]

    _, Y_tr, ts_tr, _, _, _ = load_raw_data(DATA_DIR)
    offs = (-6, -3, -2, -1, 0, 1, 2, 3, 6)
    wind_crit = WindPhysicsLoss(var_weights=(0.25, 0.25, 0.25, 0.25), grad_w=0.04, spd_w=0.05)

    if args.stage in ('fast', 'all'):
        # 1) FullDayPhysNet v8 (direct & Td->RH)
        for name, use_td in (('fullday_v8', False), ('fullday_td_v8', True)):
            print(f'\n=== Family: {name} ===', flush=True)
            for sp in ('dev', 'hold'):
                for s in seeds:
                    if _oof_exists(name, sp, s):
                        print(f'  [skip] {name}_{sp}_s{s}.npy exists', flush=True)
                        continue
                    run_fullday_v8(
                        split=sp, seed=s, feat_version='v8_cross', use_td_head=use_td,
                        w_dt=0.10, w_speed=0.05, width=36, epochs=40,
                        name=name, save_oof=True, data_dir=DATA_DIR,
                    )
            _report_family(name, seeds, Y_tr, ts_tr)

        # 2) Frame families sharing the same prepared v8_cross bundle per split
        for sp in ('dev', 'hold'):
            need_frame = any(
                not _oof_exists(fam, sp, s)
                for fam in ('resunet_v8', 'convnext_v8', 'uno_v8')
                for s in seeds
            )
            if need_frame:
                print(f'\n=== Preparing v8_cross frame bundle ({sp}) ===', flush=True)
                bundle = prepare_frame_split_data(
                    split=sp, offsets=offs, causal_mode=False, base_mode='xi',
                    compact_feats=True, feat_version='v8_cross', recency_half_life=None,
                    data_dir=DATA_DIR,
                )

                # ResUNet v8
                mcfg_res = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.14, use_syn_cond=False, dual_head=True, use_attn=False)
                for s in seeds:
                    if not _oof_exists('resunet_v8', sp, s):
                        train_frame_model(
                            build_resunet, 'PhysResUNet', mcfg_res, bundle, split=sp, seed=s,
                            offsets=offs, base_mode='xi', loss_kind='metric', mse_mix=0.0,
                            epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09,
                            name='resunet_v8', save_oof=True, use_amp=True, notes='v8_cross PhysResUNet no_rec',
                        )

                # ConvNeXt v8 + WindPhysicsLoss
                mcfg_cnx = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.12, use_attn=False, use_syn_cond=False, dual_head=True)
                for s in seeds:
                    if not _oof_exists('convnext_v8', sp, s):
                        train_frame_model(
                            build_convnext_unet, 'ConvNeXtUNet', mcfg_cnx, bundle, split=sp, seed=s,
                            offsets=offs, base_mode='xi', loss_kind='metric', mse_mix=0.0,
                            epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09,
                            name='convnext_v8', save_oof=True, use_amp=True, custom_crit=wind_crit,
                            notes='v8_cross ConvNeXtUNet + WindPhysicsLoss',
                        )

                # SpectralUNO v8
                mcfg_uno = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.12, use_syn_cond=False, dual_head=True)
                for s in seeds:
                    if not _oof_exists('uno_v8', sp, s):
                        train_frame_model(
                            build_spectral_uno, 'SpectralUNO', mcfg_uno, bundle, split=sp, seed=s,
                            offsets=offs, base_mode='xi', loss_kind='metric', mse_mix=0.0,
                            epochs=30, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09,
                            name='uno_v8', save_oof=True, use_amp=True, notes='v8_cross SpectralUNO no_rec',
                        )

        # 3) ThermoDewNet v8 (no recency decay so it excels on BOTH dev and hold)
        print('\n=== Family: thermodew_v8 ===', flush=True)
        for sp in ('dev', 'hold'):
            for s in seeds:
                if _oof_exists('thermodew_v8', sp, s):
                    print(f'  [skip] thermodew_v8_{sp}_s{s}.npy exists', flush=True)
                    continue
                run_thermo_dew_v6(
                    split=sp, seed=s, offsets=offs, feat_version='v8_cross',
                    recency_half_life=None, epochs=30, batch_size=32, lr=1.2e-3,
                    wd=8e-2, noise_std=0.09, name='thermodew_v8', save_oof=True, data_dir=DATA_DIR,
                )

        for fam in ('resunet_v8', 'convnext_v8', 'uno_v8', 'thermodew_v8'):
            _report_family(fam, seeds, Y_tr, ts_tr)

    if args.stage in ('gnn', 'all'):
        print('\n=== Family: topomesh_v8 (GNN) ===', flush=True)
        mcfg_gnn = dict(width=48, coarse_w=48, edge_dim=24, n_layers=4, static_map_ch=8, drop_path=0.08, drop2d=0.10, dual_head=True)
        for sp in ('dev', 'hold'):
            if all(_oof_exists('topomesh_v8', sp, s) for s in seeds):
                continue
            bundle = prepare_frame_split_data(
                split=sp, offsets=offs, causal_mode=False, base_mode='xi',
                compact_feats=True, feat_version='v8_cross', recency_half_life=None,
                data_dir=DATA_DIR,
            )
            for s in seeds:
                if _oof_exists('topomesh_v8', sp, s):
                    print(f'  [skip] topomesh_v8_{sp}_s{s}.npy exists', flush=True)
                    continue
                train_frame_model(
                    build_topomesh_gnn, 'TopoMeshGNN', mcfg_gnn, bundle, split=sp, seed=s,
                    offsets=offs, base_mode='xi', loss_kind='metric', mse_mix=0.0,
                    epochs=24, batch_size=24, lr=1.3e-3, wd=8e-2, noise_std=0.09,
                    name='topomesh_v8', save_oof=True, use_amp=True, custom_crit=wind_crit,
                    notes='v8_cross TopoMeshGNN L=4 w=48',
                )
        _report_family('topomesh_v8', seeds, Y_tr, ts_tr)


if __name__ == '__main__':
    main()
