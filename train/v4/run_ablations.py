"""Step 3: Controlled ablations for PhysResUNet on dev & verification on hold."""
import argparse
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.train_resunet import build_resunet
from train.v4.trainer_base import prepare_frame_split_data, train_frame_model

DATA_DIR = os.path.join(RAIZ, 'data')
WIN_SYM = (-3, -2, -1, 0, 1, 2, 3)
WIN_WIDE = (-6, -3, -2, -1, 0, 1, 2, 3, 6)
WIN_CAUSAL = (-3, -2, -1, 0)


def _run_cfg(bundle, split, base_mode, win, causal, mcfg, lk='metric', mix=0.1, boost=1.0, ep=30, wd=6e-2, noise=0.08, lr=1.2e-3, name='abl'):
    train_frame_model(
        build_resunet, 'PhysResUNet', mcfg, bundle,
        split=split, seed=0, offsets=win, causal_mode=causal, base_mode=base_mode,
        loss_kind=lk, mse_mix=mix, scored_boost=boost,
        epochs=ep, batch_size=32, lr=lr, wd=wd, noise_std=noise, ema_decay=0.99,
        name=name,
        notes=f'base={base_mode},compact={bundle["compact_feats"]},attn={mcfg["use_attn"]},causal={causal},lk={lk},mix={mix},b={boost},wd={wd},n={noise}',
    )


def stage_core():
    mcfg_no = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.12, use_attn=False, use_syn_cond=False, dual_head=True)
    mcfg_att = dict(mcfg_no, use_attn=True)

    bundle_hb = prepare_frame_split_data(split='dev', offsets=WIN_SYM, causal_mode=False, base_mode='xi_hbias', compact_feats=True, data_dir=DATA_DIR)
    _run_cfg(bundle_hb, 'dev', 'xi_hbias', WIN_SYM, False, mcfg_no, name='abl2_hb_noattn')
    _run_cfg(bundle_hb, 'dev', 'xi_hbias', WIN_SYM, False, mcfg_att, name='abl2_hb_attn')

    bundle_xi = prepare_frame_split_data(split='dev', offsets=WIN_SYM, causal_mode=False, base_mode='xi', compact_feats=True, data_dir=DATA_DIR)
    _run_cfg(bundle_xi, 'dev', 'xi', WIN_SYM, False, mcfg_no, name='abl2_xi_noattn')

    bundle_cl = prepare_frame_split_data(split='dev', offsets=WIN_SYM, causal_mode=False, base_mode='clim', compact_feats=True, data_dir=DATA_DIR)
    _run_cfg(bundle_cl, 'dev', 'clim', WIN_SYM, False, mcfg_no, name='abl2_clim_noattn')


def stage_loss_win(best_base='xi', use_attn=False):
    mcfg = dict(width=32, coarse_w=48, static_map_ch=8, drop_path=0.08, drop2d=0.12, use_attn=use_attn, use_syn_cond=False, dual_head=True)
    bundle = prepare_frame_split_data(split='dev', offsets=WIN_SYM, causal_mode=False, base_mode=best_base, compact_feats=True, data_dir=DATA_DIR)

    _run_cfg(bundle, 'dev', best_base, WIN_SYM, False, mcfg, lk='metric', mix=0.0, boost=1.0, name='abl3_pure_metric')
    _run_cfg(bundle, 'dev', best_base, WIN_SYM, False, mcfg, lk='mse_s', mix=1.0, boost=1.0, name='abl3_mse_s')
    mcfg_hi = dict(mcfg, drop_path=0.10, drop2d=0.16)
    _run_cfg(bundle, 'dev', best_base, WIN_SYM, False, mcfg_hi, wd=1e-1, noise=0.10, name='abl3_highreg')

    bundle_w = prepare_frame_split_data(split='dev', offsets=WIN_WIDE, causal_mode=False, base_mode=best_base, compact_feats=True, data_dir=DATA_DIR)
    _run_cfg(bundle_w, 'dev', best_base, WIN_WIDE, False, mcfg, name='abl3_win_wide')

    bundle_c = prepare_frame_split_data(split='dev', offsets=WIN_CAUSAL, causal_mode=True, base_mode=best_base, compact_feats=True, data_dir=DATA_DIR)
    _run_cfg(bundle_c, 'dev', best_base, WIN_CAUSAL, True, mcfg, name='abl3_win_causal')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['core', 'loss_win'])
    ap.add_argument('--best_base', default='xi_hbias')
    ap.add_argument('--use_attn', action='store_true')
    args = ap.parse_args()
    if args.stage == 'core':
        stage_core()
    elif args.stage == 'loss_win':
        stage_loss_win(args.best_base, use_attn=args.use_attn)
