"""Step 4: Train multi-seed OOF predictions on dev & hold across all 4 diverse families + spec00.
Skips any seed whose OOF .npy already exists so runs are 100% resumable.
"""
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
from train.v4.train_st_daynet import run_st_daynet
from train.v4.trainer_base import prepare_frame_split_data, train_frame_model

DATA_DIR = os.path.join(RAIZ, 'data')
OOF_DIR = os.path.join(AQUI, 'oof')
LOG_CSV = os.path.join(AQUI, 'experiment_log.csv')


def _oof_exists(fam, split, seed, is_00=False):
    nm = f'{fam}_00_{split}_s{seed}.npy' if is_00 else f'{fam}_{split}_s{seed}.npy'
    return os.path.exists(os.path.join(OOF_DIR, nm))


def _log_family_ensemble(fam, split, Y_tr, ts_tr):
    tr_m, va_m, _ = get_split_masks(ts_tr, split)
    lo = Y_tr[tr_m].min(axis=(0, 1, 2))
    hi = Y_tr[tr_m].max(axis=(0, 1, 2))
    paths = sorted(glob.glob(os.path.join(OOF_DIR, f'{fam}_{split}_s*.npy')))
    if not paths:
        return
    ens = np.clip(np.mean([np.load(p).astype(np.float64) for p in paths], axis=0), lo, hi).astype(np.float32)
    res = evaluate_predictions(ens, Y_tr[va_m], ts_tr[va_m], label=f'{fam}_ens{len(paths)}_{split}')
    print('>>> ' + format_eval(res), flush=True)
    log_experiment(LOG_CSV, eval_to_log_row(res, split, 0.0, f'{len(paths)}-seed family ensemble'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--families', default='resunet,convnext,uno,stday,spec00')
    ap.add_argument('--splits', default='dev,hold')
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--seeds00', type=int, default=5)
    ap.add_argument('--offsets', default='-6,-3,-2,-1,0,1,2,3,6')
    ap.add_argument('--causal', action='store_true')
    ap.add_argument('--base_mode', default='xi')
    ap.add_argument('--mse_mix', type=float, default=0.0)
    ap.add_argument('--wd', type=float, default=8e-2)
    ap.add_argument('--noise', type=float, default=0.09)
    ap.add_argument('--drop2d', type=float, default=0.14)
    ap.add_argument('--drop_path', type=float, default=0.08)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    args = ap.parse_args()

    fams = [f.strip() for f in args.families.split(',') if f.strip()]
    splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    offs = tuple(int(x) for x in args.offsets.split(','))
    _, Y_tr, ts_tr, _, _, _ = load_raw_data(DATA_DIR)

    # 00 UTC specialist first (~30s/seed)
    if 'spec00' in fams:
        for sp in splits:
            for s in range(args.seeds00):
                if _oof_exists('spec00', sp, s, is_00=True):
                    print(f'[skip] spec00 {sp} s{s}', flush=True)
                    continue
                run_00utc_specialist(
                    split=sp, seed=s, offsets=(-3, -2, -1, 0, 1, 2, 3),
                    base_mode='ridge', epochs=80, name='spec00', save_oof=True, data_dir=DATA_DIR,
                )

    frame_fams = [f for f in fams if f in ('resunet', 'convnext', 'uno')]
    for sp in splits:
        if frame_fams:
            # Check if any frame family actually still needs training on this split
            need_any = any(
                not _oof_exists(f, sp, s)
                for f in frame_fams for s in range(args.seeds)
            )
            if need_any:
                bundle = prepare_frame_split_data(
                    split=sp, offsets=offs, causal_mode=args.causal,
                    base_mode=args.base_mode, compact_feats=True, data_dir=DATA_DIR,
                )
            else:
                bundle = None

            for f in frame_fams:
                builder, arch = {
                    'resunet': (build_resunet, 'PhysResUNet'),
                    'convnext': (build_convnext_unet, 'ConvNeXtUNet'),
                    'uno': (build_spectral_uno, 'SpectralUNO'),
                }[f]
                mcfg = dict(
                    width=32, coarse_w=48, static_map_ch=8,
                    drop_path=args.drop_path, drop2d=args.drop2d,
                    use_syn_cond=False, dual_head=True,
                )
                if f in ('resunet', 'convnext'):
                    mcfg['use_attn'] = False

                for s in range(args.seeds):
                    if _oof_exists(f, sp, s):
                        print(f'[skip] {f} {sp} s{s}', flush=True)
                        continue
                    train_frame_model(
                        builder, arch, mcfg, bundle,
                        split=sp, seed=s, offsets=offs, causal_mode=args.causal,
                        base_mode=args.base_mode, loss_kind='metric', mse_mix=args.mse_mix,
                        epochs=args.epochs, batch_size=32, lr=args.lr, wd=args.wd,
                        noise_std=args.noise, ema_decay=0.99, name=f, save_oof=True,
                        notes=f'Step4 OOF {arch} mix={args.mse_mix},win={offs},wd={args.wd},n={args.noise}',
                    )
                _log_family_ensemble(f, sp, Y_tr, ts_tr)

        if 'stday' in fams:
            for s in range(args.seeds):
                if _oof_exists('stday', sp, s):
                    print(f'[skip] stday {sp} s{s}', flush=True)
                    continue
                run_st_daynet(
                    split=sp, seed=s, offsets=offs, causal_mode=args.causal,
                    base_mode=args.base_mode, compact_feats=True,
                    mse_mix=args.mse_mix, width=32, epochs=max(args.epochs, 40),
                    batch_days=2, grad_accum=1, lr=1.5e-3, wd=args.wd, noise_std=args.noise,
                    drop_path=args.drop_path, drop2d=args.drop2d,
                    name='stday', save_oof=True, data_dir=DATA_DIR,
                )
            _log_family_ensemble('stday', sp, Y_tr, ts_tr)


if __name__ == '__main__':
    main()
