"""Train full checkpoints (4 seeds each) for Direct-Causal v11 orthogonal diversity cohort:
- dc_resunet_v11  (base_mode='clim', causal_mode=True, offsets=(-6,-3,-2,-1,0), v8_cross)
- dc_convnext_v11 (base_mode='clim', causal_mode=True, offsets=(-6,-3,-2,-1,0), v8_cross, WindPhysicsLoss)
"""
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.train_convnext_unet import build_convnext_unet
from train.v4.train_resunet import build_resunet
from train.v4.train_wind_flow_v6 import WindPhysicsLoss
from train.v4.trainer_base import prepare_frame_split_data, train_frame_model

DATA_DIR = os.path.join(RAIZ, 'data')
MODELS_DIR = os.path.join(RAIZ, 'models', 'v4')


def main():
    offs_c = (-6, -3, -2, -1, 0)
    seeds = [0, 1, 2, 3]
    wind_crit = WindPhysicsLoss(var_weights=(0.25, 0.25, 0.25, 0.25), grad_w=0.04, spd_w=0.05)

    bundle = prepare_frame_split_data(
        split='full', offsets=offs_c, causal_mode=True, base_mode='clim',
        compact_feats=True, feat_version='v8_cross', recency_half_life=None,
        data_dir=DATA_DIR,
    )

    m_res = dict(width=36, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.14, use_syn_cond=False, dual_head=True, use_attn=False)
    for s in seeds:
        p = os.path.join(MODELS_DIR, f'dc_resunet_v11_full_s{s}.pt')
        if os.path.exists(p):
            print(f'  [skip] {os.path.basename(p)} exists', flush=True)
            continue
        train_frame_model(
            build_resunet, 'PhysResUNet', m_res, bundle, split='full', seed=s,
            offsets=offs_c, causal_mode=True, base_mode='clim', loss_kind='metric', mse_mix=0.0,
            epochs=32, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09,
            name='dc_resunet_v11', save_ckpt=True, use_amp=True, notes='FULL Direct-Causal clim v8_cross ResUNet',
        )

    m_cnx = dict(width=36, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.12, use_attn=False, use_syn_cond=False, dual_head=True)
    for s in seeds:
        p = os.path.join(MODELS_DIR, f'dc_convnext_v11_full_s{s}.pt')
        if os.path.exists(p):
            print(f'  [skip] {os.path.basename(p)} exists', flush=True)
            continue
        train_frame_model(
            build_convnext_unet, 'ConvNeXtUNet', m_cnx, bundle, split='full', seed=s,
            offsets=offs_c, causal_mode=True, base_mode='clim', loss_kind='metric', mse_mix=0.0,
            epochs=32, batch_size=32, lr=1.2e-3, wd=8e-2, noise_std=0.09,
            name='dc_convnext_v11', save_ckpt=True, use_amp=True, custom_crit=wind_crit,
            notes='FULL Direct-Causal clim v8_cross ConvNeXt+WindLoss',
        )
    print('\n=== ALL Direct-Causal v11 FULL CHECKPOINTS COMPLETE ===', flush=True)


if __name__ == '__main__':
    main()
