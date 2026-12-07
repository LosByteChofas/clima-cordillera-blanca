"""Phase v11: Clean Cross-Family Noisy Student (Jul-Aug Domain Adaptation) for all v10 models.

Supports:
- Frame models on v8_cross: resunet_v8, convnext_v8, uno_v8, thermodew_v8 (with FIXED 0.12 Td scale!).
- 24h FullDayPhysNet models on v8_cross: fullday_v8, fullday_td_v8 (with dt + wind speed loss).

Uses `teacher_v10_test.npy` (792h smoothed super-ensemble from 0.52251) with stronger student noise
(Noisy Student) and keeps v5+ and 4f 100% frozen as anti-collapse anchors.
"""
import argparse
import copy
import glob
import math
import os
import sys
import time
import numpy as np
import torch

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import KaggleMetricLoss, S_SCALE, load_raw_data
from train.v4.features_v8 import assemble_features_v8, build_static_features_v8
from train.v4.generate_submission_v4 import _instantiate_model
from train.v4.train_fullday_v8 import _apply_td_day
from train.v4.train_st_daynet import group_into_day_tensors
from train.v4.train_thermo_dew_v6 import _rh_from_td_t_torch, _td_from_rh_t_torch

DATA_DIR = os.path.join(RAIZ, 'data')
MODELS_DIR = os.path.join(RAIZ, 'models', 'v4')


def finetune_v11_frame(ckpt_path, out_path, feats_tr, feats_te, Y_tr, teacher_test, sfeat_v8, epochs=10, lr=2.5e-4, pseudo_weight=0.5, noise_std=0.07, seed=0):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    arch = ckpt['arch']
    cfg = ckpt['cfg']
    norm = ckpt['norm']

    b_tr = feats_tr['Xi']
    b_te = feats_te['Xi']
    xc_all = np.concatenate([((feats_tr['coarse'] - norm['c_mu']) / norm['c_sd']), ((feats_te['coarse'] - norm['c_mu']) / norm['c_sd'])], axis=0).astype(np.float32)
    xf_all = np.concatenate([((feats_tr['fine_dyn'] - norm['f_mu']) / norm['f_sd']), ((feats_te['fine_dyn'] - norm['f_mu']) / norm['f_sd'])], axis=0).astype(np.float32)
    sv_all = np.concatenate([((feats_tr['syn_vec'] - norm['s_mu']) / norm['s_sd']), ((feats_te['syn_vec'] - norm['s_mu']) / norm['s_sd'])], axis=0).astype(np.float32)
    b_all = np.concatenate([b_tr, b_te], axis=0).astype(np.float32)
    y_all = np.concatenate([Y_tr, teacher_test.astype(np.float32)], axis=0)
    h_all = np.concatenate([feats_tr['hours_utc'], feats_te['hours_utc']], axis=0)
    l_all = np.concatenate([feats_tr['anchor00_lead'], feats_te['anchor00_lead']], axis=0)
    sw_all = np.concatenate([
        np.ones(len(Y_tr), dtype=np.float32),
        np.full(len(teacher_test), pseudo_weight, dtype=np.float32) * (feats_te['hours_utc'] > 0).astype(np.float32),
    ])

    model = _instantiate_model(arch, cfg, sfeat_v8['grid'], sfeat_v8['norm'])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt['state_dict'].items()})
    model.to(device)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=6e-2)
    bs = 32
    n_all = len(xc_all)
    total_steps = epochs * math.ceil(n_all / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    crit = KaggleMetricLoss(mse_mix=0.05, scored_boost=1.0).to(device)
    scaler = torch.amp.GradScaler('cuda', init_scale=2**12, enabled=(device == 'cuda'))

    xc_t = torch.from_numpy(xc_all).to(device)
    xf_t = torch.from_numpy(xf_all).pin_memory()
    sv_t = torch.from_numpy(sv_all).to(device)
    b_t = torch.from_numpy(b_all).to(device)
    y_t = torch.from_numpy(y_all).to(device)
    h_t = torch.from_numpy(h_all).long().to(device)
    l_t = torch.from_numpy(l_all).float().to(device)
    sw_t = torch.from_numpy(sw_all).float().to(device)

    ema_p = list(ema.parameters())
    mod_p = list(model.parameters())
    is_thermo = (arch == 'ThermoDewNet')

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n_all)
        pg, pc = torch.from_numpy(perm).to(device), torch.from_numpy(perm)
        ep_l, nb = 0.0, 0
        for i in range(0, n_all, bs):
            ig, ic = pg[i:i + bs], pc[i:i + bs]
            xc = xc_t[ig] + noise_std * torch.randn_like(xc_t[ig])
            xf = xf_t[ic].to(device, non_blocking=True)
            xf = xf + noise_std * torch.randn_like(xf)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                res = model(xc, xf, sv_t[ig], h_t[ig], l_t[ig]).float()
                if is_thermo:
                    bb = b_t[ig]
                    td_base = _td_from_rh_t_torch(bb[..., 0], bb[..., 1])
                    td_pred = td_base + res[..., 0] * 0.12
                    t_pred = bb[..., 1] + res[..., 1]
                    rh_pred = torch.clamp(_rh_from_td_t_torch(td_pred, t_pred), 0.0, 100.0)
                    pred_phys = torch.stack([rh_pred, t_pred, bb[..., 2] + res[..., 2], bb[..., 3] + res[..., 3]], dim=-1)
                else:
                    pred_phys = b_t[ig] + res
                loss = crit(pred_phys, y_t[ig], hours_utc=h_t[ig], sample_weight=sw_t[ig])
            old_s = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mod_p, 2.0)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_s:
                sched.step()
            with torch.no_grad():
                torch._foreach_mul_(ema_p, 0.99)
                torch._foreach_add_(ema_p, [p.detach() for p in mod_p], alpha=0.01)
            ep_l += float(loss.detach())
            nb += 1
        if ep == 0 or ep == epochs - 1:
            print(f'  [{os.path.basename(out_path)}] ep={ep+1:02d}/{epochs} loss={ep_l/max(nb,1):.5f}', flush=True)

    out_ckpt = copy.deepcopy(ckpt)
    out_ckpt['state_dict'] = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in ema.state_dict().items()}
    torch.save(out_ckpt, out_path)


def finetune_v11_fullday(ckpt_path, out_path, feats_tr, feats_te, Y_tr, ts_tr, teacher_test, ts_te, sfeat_v8, epochs=12, lr=2.5e-4, pseudo_weight=0.5, noise_std=0.07, seed=0):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    arch = ckpt['arch']
    cfg = ckpt['cfg']
    norm = ckpt['norm']
    use_td = bool(cfg.get('use_td_head', False))

    xc_tr = ((feats_tr['coarse'] - norm['c_mu']) / norm['c_sd']).astype(np.float32)
    xf_tr = ((feats_tr['fine_dyn'] - norm['f_mu']) / norm['f_sd']).astype(np.float32)
    sv_tr = ((feats_tr['syn_vec'] - norm['s_mu']) / norm['s_sd']).astype(np.float32)
    xc_te = ((feats_te['coarse'] - norm['c_mu']) / norm['c_sd']).astype(np.float32)
    xf_te = ((feats_te['fine_dyn'] - norm['f_mu']) / norm['f_sd']).astype(np.float32)
    sv_te = ((feats_te['syn_vec'] - norm['s_mu']) / norm['s_sd']).astype(np.float32)

    d_tr = group_into_day_tensors(xc_tr, xf_tr, sv_tr, feats_tr['Xi'], Y_tr, ts_tr)
    d_te = group_into_day_tensors(xc_te, xf_te, sv_te, feats_te['Xi'], teacher_test.astype(np.float32), ts_te)

    xc_all = np.concatenate([d_tr['xc'], d_te['xc']], axis=0)
    xf_all = np.concatenate([d_tr['xf'], d_te['xf']], axis=0)
    sv_all = np.concatenate([d_tr['sv'], d_te['sv']], axis=0)
    b_all = np.concatenate([d_tr['base'], d_te['base']], axis=0)
    y_all = np.concatenate([d_tr['y'], d_te['y']], axis=0)
    h_all = np.concatenate([d_tr['h'], d_te['h']], axis=0)
    l_all = np.concatenate([d_tr['l'], d_te['l']], axis=0)
    v_all = np.concatenate([d_tr['valid'], d_te['valid']], axis=0)

    # Sample weight per (day, hour): 1.0 on real train days, pseudo_weight on test days (0.0 on test 00 UTC)
    sw_tr = np.ones((len(d_tr['xc']), 24), dtype=np.float32)
    sw_te = np.full((len(d_te['xc']), 24), pseudo_weight, dtype=np.float32)
    sw_te[:, 0] = 0.0
    sw_all = np.concatenate([sw_tr, sw_te], axis=0)

    model = _instantiate_model(arch, cfg, sfeat_v8['grid'], sfeat_v8['norm'])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt['state_dict'].items()})
    model.to(device)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    n_days = len(xc_all)
    day_ids = np.arange(n_days)
    bs = 2
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=6e-2)
    total_steps = epochs * math.ceil(n_days / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    crit = KaggleMetricLoss(mse_mix=0.05, scored_boost=1.0).to(device)
    s_t = torch.tensor(S_SCALE, dtype=torch.float32, device=device).view(1, 1, 1, 4)
    scaler = torch.amp.GradScaler('cuda', init_scale=2**12, enabled=(device == 'cuda'))

    xc_t = torch.from_numpy(xc_all).to(device)
    xf_t = torch.from_numpy(xf_all).pin_memory()
    sv_t = torch.from_numpy(sv_all).to(device)
    b_t = torch.from_numpy(b_all).to(device)
    y_t = torch.from_numpy(y_all).to(device)
    h_t = torch.from_numpy(h_all).to(device)
    l_t = torch.from_numpy(l_all).to(device)
    v_t = torch.from_numpy(v_all).to(device)
    sw_t = torch.from_numpy(sw_all).to(device)

    ema_p = list(ema.parameters())
    mod_p = list(model.parameters())

    for ep in range(epochs):
        model.train()
        rng.shuffle(day_ids)
        ep_l, nb = 0.0, 0
        for i in range(0, n_days, bs):
            idx = day_ids[i:i + bs]
            ig = torch.from_numpy(idx).to(device)
            xc = xc_t[ig] + noise_std * torch.randn_like(xc_t[ig])
            xf = xf_t[idx].to(device, non_blocking=True)
            xf = xf + noise_std * torch.randn_like(xf)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                res = model(xc, xf, sv_t[ig], h_t[ig], l_t[ig], v_t[ig]).float()
                pred = _apply_td_day(b_t[ig], res) if use_td else (b_t[ig] + res)
                vm = v_t[ig]
                loss = crit(pred[vm], y_t[ig][vm], hours_utc=h_t[ig][vm], sample_weight=sw_t[ig][vm])
                pair_ok = vm[:, 1:-1] & vm[:, 2:]
                if pair_ok.any():
                    dp = (pred[:, 2:] - pred[:, 1:-1])[pair_ok]
                    dy = (y_t[ig][:, 2:] - y_t[ig][:, 1:-1])[pair_ok]
                    dt_loss = torch.sqrt(((dp - dy) / s_t).pow(2).mean(dim=(0, 1, 2)) + 1e-6).mean()
                    loss = loss + 0.10 * dt_loss
            old_s = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mod_p, 2.0)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_s:
                sched.step()
            with torch.no_grad():
                torch._foreach_mul_(ema_p, 0.99)
                torch._foreach_add_(ema_p, [p.detach() for p in mod_p], alpha=0.01)
            ep_l += float(loss.detach())
            nb += 1
        if ep == 0 or ep == epochs - 1:
            print(f'  [{os.path.basename(out_path)}] ep={ep+1:02d}/{epochs} loss={ep_l/max(nb,1):.5f}', flush=True)

    out_ckpt = copy.deepcopy(ckpt)
    out_ckpt['state_dict'] = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in ema.state_dict().items()}
    torch.save(out_ckpt, out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--teacher_npy', default=os.path.join(AQUI, 'teacher_v10_test.npy'))
    ap.add_argument('--families', default='fullday_td_v8,fullday_v8,thermodew_v8,convnext_v8,uno_v8,resunet_v8')
    ap.add_argument('--epochs_frame', type=int, default=10)
    ap.add_argument('--epochs_day', type=int, default=12)
    ap.add_argument('--lr', type=float, default=2.5e-4)
    ap.add_argument('--pseudo_weight', type=float, default=0.5)
    ap.add_argument('--out_suffix', default='v11')
    args = ap.parse_args()

    t0 = time.time()
    X_tr, Y_tr, ts_tr, X_te, ts_te, st = load_raw_data(DATA_DIR)
    sfeat_v8 = build_static_features_v8(st)
    offs = (-6, -3, -2, -1, 0, 1, 2, 3, 6)
    print('Precomputing shared v8_cross features for train + test...', flush=True)
    feats_tr = assemble_features_v8(X_tr, ts_tr, sfeat_v8, st, offsets=offs, limite=None, causal_mode=False, compact_feats=True, intra_day=False)
    feats_te = assemble_features_v8(X_te, ts_te, sfeat_v8, st, offsets=offs, limite=None, causal_mode=False, compact_feats=True, intra_day=False)
    teacher = np.load(args.teacher_npy)
    print(f'Loaded teacher {args.teacher_npy} shape={teacher.shape} ({time.time()-t0:.1f}s)', flush=True)

    for fam in [x.strip() for x in args.families.split(',') if x.strip()]:
        pats = sorted(glob.glob(os.path.join(MODELS_DIR, f'{fam}_full_s*.pt')))
        assert pats, f'No checkpoints for {fam}'
        print(f'\n=== Noisy Student v11: {fam} ({len(pats)} ckpts) ===', flush=True)
        for s_i, p in enumerate(pats):
            out_p = os.path.join(MODELS_DIR, f'{fam}_{args.out_suffix}_full_s{s_i}.pt')
            if os.path.exists(out_p):
                print(f'  [skip] {os.path.basename(out_p)} exists', flush=True)
                continue
            if fam.startswith('fullday'):
                finetune_v11_fullday(p, out_p, feats_tr, feats_te, Y_tr, ts_tr, teacher, ts_te, sfeat_v8, epochs=args.epochs_day, lr=args.lr, pseudo_weight=args.pseudo_weight, seed=s_i)
            else:
                finetune_v11_frame(p, out_p, feats_tr, feats_te, Y_tr, teacher, sfeat_v8, epochs=args.epochs_frame, lr=args.lr, pseudo_weight=args.pseudo_weight, seed=s_i)
    print(f'\n=== ALL Noisy Student v11 COMPLETE ({(time.time()-t0)/60:.1f} min) ===', flush=True)


if __name__ == '__main__':
    main()
