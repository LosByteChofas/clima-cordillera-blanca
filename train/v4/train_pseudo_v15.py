"""Phase v15: Clean Round-1 Cross-Family Noisy Student (Jul-Aug Domain Adaptation) for all v15 Specialists.

Fine-tunes our new v15 full checkpoints on (train + test) using our new best smoothed v15_raw teacher
(`train/v4/cache_test/teacher_v15_test.npy`), with:
- Exact physics losses per specialist (WindOnlyPhysicsLoss, ThermoOnlyPhysicsLoss, KaggleMetricLoss)
- Exact 0.12 Td scale + clamp(0, 100) for ThermoSpecialistNet & ThermoDewNet
- Strict 00 UTC masking on test pseudo-labels (pseudo_weight = 0.45 on 01-23 UTC only)
- Stronger student input noise (0.09) + gentle lr=2.2e-4 for 10 epochs (frame) / 22 epochs (FullDay3D)
- 100% resumable: skips checkpoints already saved in models/v4/*_v15ns_full_s*.pt.
"""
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
from train.v4.features_v8 import build_static_features_v8
from train.v4.features_v9 import assemble_features_v9
from train.v4.generate_submission_v4 import _instantiate_model
from train.v4.train_fullday3d_v15 import _apply_fullday3d_output
from train.v4.train_specialists_v15 import ThermoOnlyPhysicsLoss, WindOnlyPhysicsLoss
from train.v4.train_st_daynet import group_into_day_tensors
from train.v4.train_thermo_dew_v6 import _rh_from_td_t_torch, _td_from_rh_t_torch

DATA_DIR = os.path.join(RAIZ, 'data')
MODELS_DIR = os.path.join(RAIZ, 'models', 'v4')
CACHE_DIR = os.path.join(AQUI, 'cache_test')


def finetune_v15_frame(ckpt_path, out_path, feats_tr, feats_te, Y_tr, teacher_test, sfeat_v8,
                       epochs=10, lr=2.2e-4, pseudo_weight=0.45, noise_std=0.09, seed=0):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    t0 = time.time()

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    arch = ckpt['arch']
    cfg = ckpt['cfg']
    norm = ckpt['norm']

    xc_all = np.concatenate([((feats_tr['coarse'] - norm['c_mu']) / norm['c_sd']),
                             ((feats_te['coarse'] - norm['c_mu']) / norm['c_sd'])], axis=0).astype(np.float32)
    xf_all = np.concatenate([((feats_tr['fine_dyn'] - norm['f_mu']) / norm['f_sd']),
                             ((feats_te['fine_dyn'] - norm['f_mu']) / norm['f_sd'])], axis=0).astype(np.float32)
    sv_all = np.concatenate([((feats_tr['syn_vec'] - norm['s_mu']) / norm['s_sd']),
                             ((feats_te['syn_vec'] - norm['s_mu']) / norm['s_sd'])], axis=0).astype(np.float32)
    b_all = np.concatenate([feats_tr['Xi'], feats_te['Xi']], axis=0).astype(np.float32)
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
    bs = 16
    n_all = len(xc_all)
    total_steps = epochs * math.ceil(n_all / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda', init_scale=2**12, enabled=(device == 'cuda'))

    crit_all = KaggleMetricLoss(mse_mix=0.05, scored_boost=1.0).to(device)
    crit_w = WindOnlyPhysicsLoss().to(device)
    crit_t = ThermoOnlyPhysicsLoss().to(device)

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

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n_all)
        pg, pc = torch.from_numpy(perm).to(device), torch.from_numpy(perm)
        for i in range(0, n_all, bs):
            ig, ic = pg[i:i + bs], pc[i:i + bs]
            xc = xc_t[ig] + noise_std * torch.randn_like(xc_t[ig])
            xf = xf_t[ic].to(device, non_blocking=True)
            xf = xf + noise_std * torch.randn_like(xf)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                r = model(xc, xf, sv_t[ig], h_t[ig], l_t[ig]).float()
                bb = b_t[ig]
                yy = y_t[ig]
                ww = sw_t[ig]
                if arch == 'WindSpecialistNet':
                    pred_uv = bb[..., 2:4] + r
                    # Sample-weighted UV RMSE + physics terms
                    m_tr = ww > 0.75
                    m_te = (ww > 0.01) & (~m_tr)
                    loss = 0.0
                    if m_tr.any():
                        loss = loss + crit_w(pred_uv[m_tr], yy[m_tr, ..., 2:4])
                    if m_te.any():
                        loss = loss + pseudo_weight * crit_w(pred_uv[m_te], yy[m_te, ..., 2:4])
                elif arch == 'ThermoSpecialistNet':
                    td_base = _td_from_rh_t_torch(bb[..., 0], bb[..., 1])
                    td_pred = td_base + r[..., 0] * 0.12
                    t_pred = bb[..., 1] + r[..., 1]
                    rh_pred = torch.clamp(_rh_from_td_t_torch(td_pred, t_pred), 0.0, 100.0)
                    pred_rt = torch.stack([rh_pred, t_pred], dim=-1)
                    m_tr = ww > 0.75
                    m_te = (ww > 0.01) & (~m_tr)
                    loss = 0.0
                    if m_tr.any():
                        loss = loss + crit_t(pred_rt[m_tr], yy[m_tr, ..., 0:2])
                    if m_te.any():
                        loss = loss + pseudo_weight * crit_t(pred_rt[m_te], yy[m_te, ..., 0:2])
                elif arch == 'ThermoDewNet':
                    td_base = _td_from_rh_t_torch(bb[..., 0], bb[..., 1])
                    td_pred = td_base + r[..., 0] * 0.12
                    t_pred = bb[..., 1] + r[..., 1]
                    rh_pred = torch.clamp(_rh_from_td_t_torch(td_pred, t_pred), 0.0, 100.0)
                    pred = torch.stack([rh_pred, t_pred, bb[..., 2] + r[..., 2], bb[..., 3] + r[..., 3]], dim=-1)
                    loss = crit_all(pred, yy, hours_utc=h_t[ig], sample_weight=ww)
                else:
                    pred = bb + r
                    loss = crit_all(pred, yy, hours_utc=h_t[ig], sample_weight=ww)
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

    ckpt_out = dict(ckpt)
    ckpt_out['state_dict'] = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in ema.state_dict().items()}
    torch.save(ckpt_out, out_path)
    print(f'  [NS v15] Saved {os.path.basename(out_path)} ({time.time()-t0:.1f}s)', flush=True)


def finetune_v15_fullday3d(ckpt_path, out_path, feats_tr, feats_te, Y_tr, ts_tr, teacher_test, ts_te, sfeat_v8,
                           epochs=22, lr=2.2e-4, pseudo_weight=0.45, noise_std=0.09, seed=0):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    t0 = time.time()

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ckpt['cfg']
    norm = ckpt['norm']
    t_mode = str(cfg.get('target_mode', 'wind_only'))

    xc_tr = ((feats_tr['coarse'] - norm['c_mu']) / norm['c_sd']).astype(np.float32)
    xf_tr = ((feats_tr['fine_dyn'] - norm['f_mu']) / norm['f_sd']).astype(np.float32)
    sv_tr = ((feats_tr['syn_vec'] - norm['s_mu']) / norm['s_sd']).astype(np.float32)
    d_tr = group_into_day_tensors(xc_tr, xf_tr, sv_tr, feats_tr['Xi'], Y_tr, ts_tr)

    xc_te = ((feats_te['coarse'] - norm['c_mu']) / norm['c_sd']).astype(np.float32)
    xf_te = ((feats_te['fine_dyn'] - norm['f_mu']) / norm['f_sd']).astype(np.float32)
    sv_te = ((feats_te['syn_vec'] - norm['s_mu']) / norm['s_sd']).astype(np.float32)
    d_te = group_into_day_tensors(xc_te, xf_te, sv_te, feats_te['Xi'], teacher_test.astype(np.float32), ts_te)

    # Concatenate train days + test days with is_test flag
    days = {k: np.concatenate([d_tr[k], d_te[k]], axis=0) for k in ('xc', 'xf', 'sv', 'h', 'l', 'valid', 'base', 'y')}
    is_te_day = np.concatenate([np.zeros(len(d_tr['xc']), dtype=bool), np.ones(len(d_te['xc']), dtype=bool)])

    model = _instantiate_model('FullDay3DPhysNet', cfg, sfeat_v8['grid'], sfeat_v8['norm'])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt['state_dict'].items()})
    model.to(device)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=6e-2)
    bs = 1
    n_days = len(days['xc'])
    total_steps = epochs * math.ceil(n_days / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda', init_scale=2**12, enabled=(device == 'cuda'))
    w_loss = WindOnlyPhysicsLoss().to(device)
    t_loss = ThermoOnlyPhysicsLoss().to(device)
    s_t = torch.tensor(S_SCALE, dtype=torch.float32, device=device)

    ema_p = list(ema.parameters())
    mod_p = list(model.parameters())

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n_days)
        for i in range(0, n_days, bs):
            idx = perm[i:i + bs]
            xc = torch.from_numpy(days['xc'][idx]).to(device) + noise_std * torch.randn((len(idx), *days['xc'].shape[1:]), device=device)
            xf = torch.from_numpy(days['xf'][idx]).to(device) + noise_std * torch.randn((len(idx), *days['xf'].shape[1:]), device=device)
            sv = torch.from_numpy(days['sv'][idx]).to(device)
            hh = torch.from_numpy(days['h'][idx]).to(device)
            ll = torch.from_numpy(days['l'][idx]).to(device)
            vm = torch.from_numpy(days['valid'][idx]).to(device)
            bb = torch.from_numpy(days['base'][idx]).to(device)
            yy = torch.from_numpy(days['y'][idx]).to(device)
            te_f = is_te_day[idx]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                raw = model(xc, xf, sv, hh, ll, vm).float()
                pred = _apply_fullday3d_output(bb, raw, t_mode)

                loss = 0.0
                for bi in range(len(idx)):
                    vm_i = vm[bi] > 0.5
                    if te_f[bi]:
                        vm_i = vm_i & (hh[bi] > 0)  # never pseudo-label 00 UTC
                    if not vm_i.any():
                        continue
                    wt = pseudo_weight if te_f[bi] else 1.0
                    pv, yv = pred[bi, vm_i], yy[bi, vm_i]
                    if t_mode == 'wind_only':
                        li = w_loss(pv[..., 2:4], yv[..., 2:4])
                    else:
                        li = t_loss(pv[..., 0:2], yv[..., 0:2])
                    # Temporal consistency on 01..23 UTC
                    m1 = (vm[bi, 2:] > 0.5) & (vm[bi, 1:-1] > 0.5)
                    if m1.any():
                        dp1 = (pred[bi, 2:] - pred[bi, 1:-1])[m1]
                        dy1 = (yy[bi, 2:] - yy[bi, 1:-1])[m1]
                        if t_mode == 'wind_only':
                            li = li + 0.08 * 0.5 * torch.sum(torch.sqrt(torch.mean((dp1[..., 2:4] - dy1[..., 2:4]) ** 2, dim=(0, 1, 2)) + 1e-8) / s_t[2:4])
                        else:
                            li = li + 0.06 * 0.5 * torch.sum(torch.sqrt(torch.mean((dp1[..., 0:2] - dy1[..., 0:2]) ** 2, dim=(0, 1, 2)) + 1e-8) / s_t[0:2])
                    loss = loss + wt * li
                loss = loss / max(len(idx), 1)
            old_s = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mod_p, 2.0)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_s:
                sched.step()
            with torch.no_grad():
                torch._foreach_mul_(ema_p, 0.985)
                torch._foreach_add_(ema_p, [p.detach() for p in mod_p], alpha=0.015)

    ckpt_out = dict(ckpt)
    ckpt_out['state_dict'] = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in ema.state_dict().items()}
    torch.save(ckpt_out, out_path)
    print(f'  [NS v15 3D] Saved {os.path.basename(out_path)} ({time.time()-t0:.1f}s)', flush=True)


def main():
    teacher_path = os.path.join(CACHE_DIR, 'teacher_v15_test.npy')
    assert os.path.exists(teacher_path), f'Missing {teacher_path}! Run generar_submission_v15.py --stage raw first.'
    teacher_test = np.load(teacher_path).astype(np.float32)
    print(f'Loaded v15 teacher: {teacher_test.shape} | RH={teacher_test[...,0].mean():.2f} T={teacher_test[...,1].mean():.2f}', flush=True)

    X_tr, Y_tr, ts_tr, X_te, ts_te, st = load_raw_data(DATA_DIR)
    sfeat_v8 = build_static_features_v8(st)
    offs = (-6, -3, -2, -1, 0, 1, 2, 3, 6)
    print('Assembling v9 features for train + test...', flush=True)
    feats_tr = assemble_features_v9(X_tr, ts_tr, sfeat_v8, st, offsets=offs, limite=None, causal_mode=False, compact_feats=True)
    feats_te = assemble_features_v9(X_te, ts_te, sfeat_v8, st, offsets=offs, limite=None, causal_mode=False, compact_feats=True)

    frame_fams = ['thermo_spec_v9', 'wind_spec_v9', 'windflow_v9', 'thermodew_v9']
    for fam in frame_fams:
        for p in sorted(glob.glob(os.path.join(MODELS_DIR, f'{fam}_full_s*.pt'))):
            base = os.path.basename(p).replace('_full_s', '_v15ns_full_s')
            out_p = os.path.join(MODELS_DIR, base)
            if os.path.exists(out_p):
                print(f'  [skip] {base} exists', flush=True)
                continue
            seed = int(base.rsplit('_s', 1)[1].replace('.pt', ''))
            finetune_v15_frame(p, out_p, feats_tr, feats_te, Y_tr, teacher_test, sfeat_v8, seed=100 + seed)
            torch.cuda.empty_cache()

    fd_fams = ['fd3d_wind_v9', 'fd3d_thermo_v9']
    for fam in fd_fams:
        for p in sorted(glob.glob(os.path.join(MODELS_DIR, f'{fam}_full_s*.pt'))):
            base = os.path.basename(p).replace('_full_s', '_v15ns_full_s')
            out_p = os.path.join(MODELS_DIR, base)
            if os.path.exists(out_p):
                print(f'  [skip] {base} exists', flush=True)
                continue
            seed = int(base.rsplit('_s', 1)[1].replace('.pt', ''))
            finetune_v15_fullday3d(p, out_p, feats_tr, feats_te, Y_tr, ts_tr, teacher_test, ts_te, sfeat_v8, seed=200 + seed)
            torch.cuda.empty_cache()

    print('\n=== ALL NOISY STUDENT v15 FINE-TUNING COMPLETE ===', flush=True)


if __name__ == '__main__':
    main()
