"""Step 5: Train final full-data checkpoints into models/v4/ using 100% of train.npz.
Resumable: skips any seed whose .pt checkpoint already exists in models/v4/.
"""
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
from train.v4.train_st_daynet import run_st_daynet
from train.v4.trainer_base import prepare_frame_split_data, train_frame_model

DATA_DIR = os.path.join(RAIZ, 'data')
CKPT_DIR = os.path.join(RAIZ, 'models', 'v4')


def _ckpt_exists(fam, seed):
    return os.path.exists(os.path.join(CKPT_DIR, f'{fam}_full_s{seed}.pt'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--families', default='resunet,convnext,uno,stday,spec00')
    ap.add_argument('--seeds', type=int, default=5)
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
    offs = tuple(int(x) for x in args.offsets.split(','))
    os.makedirs(CKPT_DIR, exist_ok=True)

    if 'spec00' in fams:
        for s in range(args.seeds00):
            if _ckpt_exists('spec00', s):
                print(f'[skip] spec00 full s{s}', flush=True)
                continue
            run_00utc_specialist(
                split='full', seed=s, offsets=(-3, -2, -1, 0, 1, 2, 3),
                base_mode='ridge', epochs=80, name='spec00', save_ckpt=True, data_dir=DATA_DIR,
            )

    frame_fams = [f for f in fams if f in ('resunet', 'convnext', 'uno')]
    if frame_fams:
        need_any = any(not _ckpt_exists(f, s) for f in frame_fams for s in range(args.seeds))
        bundle = prepare_frame_split_data(
            split='full', offsets=offs, causal_mode=args.causal,
            base_mode=args.base_mode, compact_feats=True, data_dir=DATA_DIR,
        ) if need_any else None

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
                if _ckpt_exists(f, s):
                    print(f'[skip] {f} full s{s}', flush=True)
                    continue
                train_frame_model(
                    builder, arch, mcfg, bundle,
                    split='full', seed=s, offsets=offs, causal_mode=args.causal,
                    base_mode=args.base_mode, loss_kind='metric', mse_mix=args.mse_mix,
                    epochs=args.epochs, batch_size=32, lr=args.lr, wd=args.wd,
                    noise_std=args.noise, ema_decay=0.99, name=f, save_ckpt=True,
                    notes=f'Step5 full {arch}',
                )

    if 'stday' in fams:
        for s in range(args.seeds):
            if _ckpt_exists('stday', s):
                print(f'[skip] stday full s{s}', flush=True)
                continue
            run_st_daynet(
                split='full', seed=s, offsets=offs, causal_mode=args.causal,
                base_mode=args.base_mode, compact_feats=True,
                mse_mix=args.mse_mix, width=32, epochs=max(args.epochs, 40),
                batch_days=2, grad_accum=1, lr=1.5e-3, wd=args.wd, noise_std=args.noise,
                drop_path=args.drop_path, drop2d=args.drop2d,
                name='stday', save_ckpt=True, data_dir=DATA_DIR,
            )


if __name__ == '__main__':
    main()
