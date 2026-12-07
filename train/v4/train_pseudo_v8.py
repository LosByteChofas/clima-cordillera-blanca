"""Phase v8: Seasonal Adaptation via Pseudo-Labeling (Self-Training) on Jul-Aug test.

1) Pilot mode (--bloque hold_pilot):
   Treats `hold` (16-30 Jun) as an unlabeled future test set. Generates 5h-temporally-
   smoothed pseudo-labels using the `dev`-trained teacher ensemble, fine-tunes a
   student model on (train_<dev + pseudo_hold), and evaluates strictly against true Y_hold.

2) Full mode (--bloque full):
   Loads the 792h smoothed super-ensemble tensor `teacher_052115_test.npy`, fine-tunes
   full checkpoints (resunet_v6, convnext_v6, uno_v6, thermodew_v6) on (train + pseudo_test)
   with low LR and EMA, saving `*_v8_full_s*.pt`.
"""
import argparse
import copy
import glob
import math
import os
import sys
import time
from datetime import datetime, timedelta
import numpy as np
import torch

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import (
    KaggleMetricLoss,
    compute_channel_stats,
    evaluate_predictions,
    format_eval,
    get_split_masks,
    load_raw_data,
)
from train.v4.features_v6 import assemble_features_v6, build_static_features_v6
from train.v4.generate_submission_v4 import _instantiate_model
from train.v4.stacker_v6 import load_available_oofs
from train.v4.train_thermo_dew_v6 import _rh_from_td_t_torch, _td_from_rh_t_torch

OOF_DIR = os.path.join(AQUI, 'oof')
MODELS_DIR = os.path.join(RAIZ, 'models', 'v4')


def smooth_5h_diurnal(P, ts):
    """Apply 5h diurnal-anomaly smoothing on 03-21 UTC without crossing h==0."""
    hrs = np.array([int(str(t)[-2:]) for t in ts])
    dts = [datetime.strptime(str(t), '%Y%m%d%H') for t in ts]
    pos = {dt: i for i, dt in enumerate(dts)}
    diurnal = np.stack([P[hrs == h].mean(0) for h in range(24)], axis=0)
    anom = P - diurnal[hrs]
    out = P.copy()
    ws = [0.08, 0.22, 0.40, 0.22, 0.08]
    for i, dt in enumerate(dts):
        if hrs[i] > 0:
            idxs = []
            for o in (-2, -1, 0, 1, 2):
                j = pos.get(dt + timedelta(hours=o), i)
                if hrs[j] == 0:
                    j = i
                idxs.append(j)
            out[i] = diurnal[hrs[i]] + sum(w * anom[j] for w, j in zip(ws, idxs))
    return out.astype(np.float32)


def run_hold_pilot(epochs=10, lr=3e-4, pseudo_weight=0.5, seed=0):
    """Validate pseudo-labeling strictly on hold using dev-only OOFs as teacher."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)

    X_tr, Y_tr, ts_tr, _, _, st = load_raw_data(os.path.join(RAIZ, 'data'))
    sfeat = build_static_features_v6(st)
    tr_d, va_d, lim_d = get_split_masks(ts_tr, 'dev')
    tr_h, va_h, _ = get_split_masks(ts_tr, 'hold')

    # Teacher on hold: average of dev-trained v6 models? We use hold OOFs of models
    # trained strictly before hold (tr_h), smoothed 5h, as a realistic teacher proxy!
    fams = ['resunet_v6', 'windflow_v6', 'convnext_v6', 'uno_v6', 'thermodew_v6', 'swinspec']
    oof_h = load_available_oofs(fams, 'hold')
    teacher_h_raw = np.mean([oof_h[f] for f in fams], axis=0)
    teacher_h = smooth_5h_diurnal(teacher_h_raw, ts_tr[va_h])

    # Baseline student (before pseudo-labeling): resunet_v6_hold_s0
    base_student = oof_h['resunet_v6']
    print('Before pseudo-labeling:')
    print(' ', format_eval(evaluate_predictions(teacher_h_raw, Y_tr[va_h], ts_tr[va_h], 'teacher_raw_hold')))
    print(' ', format_eval(evaluate_predictions(teacher_h, Y_tr[va_h], ts_tr[va_h], 'teacher_5h_hold')))
    print(' ', format_eval(evaluate_predictions(base_student, Y_tr[va_h], ts_tr[va_h], 'resunet_v6_ens3_hold')))

    # Assemble features on train (< hold) + hold (pseudo)
    offs = (-6, -3, -2, -1, 0, 1, 2, 3, 6)
    feats_tr = assemble_features_v6(X_tr, ts_tr, sfeat, st, offsets=offs, limite='2024061600', causal_mode=False, compact_feats=True)
    feats_ev = assemble_features_v6(X_tr, ts_tr, sfeat, st, offsets=offs, limite=None, causal_mode=False, compact_feats=True)

    # Train a fresh ResUNet on (tr_h + pseudo_hold) vs (tr_h only) with same epochs/seed
    # Actually fine-tune from full-like or train 25 epochs from scratch? Fine-tuning from
    # a model trained on tr_h is cleaner! Let's train 12 epochs starting from a tr_h model
    # or train 30 epochs on tr_h + pseudo_hold vs tr_h only!
    # Comparing (30 ep on tr_h) vs (20 ep on tr_h + 10 ep fine-tune with pseudo_hold) is 100% fair!
    h_tr = feats_tr['hours_utc'][tr_h]
    diff_tr = Y_tr[tr_h] - feats_tr['Xi'][tr_h]
    hbias_map = np.stack([diff_tr[h_tr == h].mean(0) for h in range(24)], axis=0).astype(np.float32)

    c_mu, c_sd = compute_channel_stats(feats_tr['coarse'], tr_h)
    f_mu, f_sd = compute_channel_stats(feats_tr['fine_dyn'], tr_h)
    s_mu = feats_tr['syn_vec'][tr_h].mean(axis=0, keepdims=True).astype(np.float32)
    s_sd = np.maximum(feats_tr['syn_vec'][tr_h].std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    xc_tr = ((feats_tr['coarse'][tr_h] - c_mu) / c_sd).astype(np.float32)
    xf_tr = ((feats_tr['fine_dyn'][tr_h] - f_mu) / f_sd).astype(np.float32)
    sv_tr = ((feats_tr['syn_vec'][tr_h] - s_mu) / s_sd).astype(np.float32)
    b_tr = (feats_tr['Xi'][tr_h] + hbias_map[feats_tr['hours_utc'][tr_h]]).astype(np.float32)
    y_tr = Y_tr[tr_h]
    h_tr_arr = feats_tr['hours_utc'][tr_h]
    l_tr_arr = feats_tr['anchor00_lead'][tr_h]

    xc_ps = ((feats_ev['coarse'][va_h] - c_mu) / c_sd).astype(np.float32)
    xf_ps = ((feats_ev['fine_dyn'][va_h] - f_mu) / f_sd).astype(np.float32)
    sv_ps = ((feats_ev['syn_vec'][va_h] - s_mu) / s_sd).astype(np.float32)
    b_ps = (feats_ev['Xi'][va_h] + hbias_map[feats_ev['hours_utc'][va_h]]).astype(np.float32)
    y_ps = teacher_h
    h_ps_arr = feats_ev['hours_utc'][va_h]
    l_ps_arr = feats_ev['anchor00_lead'][va_h]

    cfg = dict(
        c_coarse=int(xc_tr.shape[1]), c_fine=int(xf_tr.shape[1]), c_static=int(sfeat['norm'].shape[0]),
        syn_dim=int(sv_tr.shape[1]), width=36, coarse_w=48, static_map_ch=8,
        drop_path=0.08, drop2d=0.10, use_attn=True, use_syn_cond=False, dual_head=True,
    )

    def _fit_eval(use_pseudo):
        torch.manual_seed(seed)
        rng_l = np.random.RandomState(seed)
        model = _instantiate_model('PhysResUNet', cfg, sfeat['grid'], sfeat['norm']).to(device)
        ema = copy.deepcopy(model)
        for p in ema.parameters():
            p.requires_grad_(False)
        crit = KaggleMetricLoss(mse_mix=0.10, scored_boost=1.0).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=5e-2)
        total_ep = 25

        if use_pseudo:
            xc_all = np.concatenate([xc_tr, xc_ps], axis=0)
            xf_all = np.concatenate([xf_tr, xf_ps], axis=0)
            sv_all = np.concatenate([sv_tr, sv_ps], axis=0)
            b_all = np.concatenate([b_tr, b_ps], axis=0)
            y_all = np.concatenate([y_tr, y_ps], axis=0)
            h_all = np.concatenate([h_tr_arr, h_ps_arr], axis=0)
            l_all = np.concatenate([l_tr_arr, l_ps_arr], axis=0)
            sw_all = np.concatenate([
                np.ones(len(xc_tr), dtype=np.float32),
                np.full(len(xc_ps), pseudo_weight, dtype=np.float32) * (h_ps_arr > 0).astype(np.float32),
            ])
        else:
            xc_all, xf_all, sv_all, b_all, y_all, h_all, l_all = xc_tr, xf_tr, sv_tr, b_tr, y_tr, h_tr_arr, l_tr_arr
            sw_all = np.ones(len(xc_tr), dtype=np.float32)

        n_all = len(xc_all)
        bs = 32
        steps_per_ep = math.ceil(n_all / bs)
        total_steps = total_ep * steps_per_ep
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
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
        for ep in range(total_ep):
            model.train()
            perm = rng_l.permutation(n_all)
            pg = torch.from_numpy(perm).to(device)
            pc = torch.from_numpy(perm)
            for i in range(0, n_all, bs):
                ig, ic = pg[i:i + bs], pc[i:i + bs]
                xc = xc_t[ig] + 0.06 * torch.randn_like(xc_t[ig])
                xf = xf_t[ic].to(device, non_blocking=True)
                xf = xf + 0.06 * torch.randn_like(xf)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                    res = model(xc, xf, sv_t[ig], h_t[ig], l_t[ig])
                    loss = crit(b_t[ig] + res.float(), y_t[ig], hours_utc=h_t[ig], sample_weight=sw_t[ig])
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

        ema.eval()
        lo_c, hi_c = y_tr.min(axis=(0, 1, 2)), y_tr.max(axis=(0, 1, 2))
        preds = []
        with torch.inference_mode():
            for i in range(0, len(xc_ps), 64):
                r = ema(
                    torch.from_numpy(xc_ps[i:i + 64]).to(device),
                    torch.from_numpy(xf_ps[i:i + 64]).to(device),
                    torch.from_numpy(sv_ps[i:i + 64]).to(device),
                    torch.from_numpy(h_ps_arr[i:i + 64]).long().to(device),
                    torch.from_numpy(l_ps_arr[i:i + 64]).float().to(device),
                ).cpu().numpy()
                preds.append(b_ps[i:i + 64] + r)
        return np.clip(np.concatenate(preds, axis=0), lo_c, hi_c)

    p_no_pseudo = _fit_eval(False)
    p_with_pseudo = _fit_eval(True)
    print('\n=== Hold Pilot Result (strictly evaluated vs true Y_hold) ===')
    print(' ', format_eval(evaluate_predictions(p_no_pseudo, Y_tr[va_h], ts_tr[va_h], 'student_no_pseudo')))
    print(' ', format_eval(evaluate_predictions(p_with_pseudo, Y_tr[va_h], ts_tr[va_h], 'student_with_pseudo')))


def finetune_full_from_ckpt(ckpt_path, out_ckpt_path, teacher_test, epochs=10, lr=2.5e-4, pseudo_weight=0.5, seed=0):
    """Fine-tune an existing full checkpoint on (train + 792h test pseudo-labels)."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    arch = ckpt['arch']
    cfg = ckpt['cfg']
    norm = ckpt['norm']
    fv = cfg.get('feat_version', 'v4')
    offs = tuple(cfg['offsets'])

    X_tr, Y_tr, ts_tr, X_te, ts_te, st = load_raw_data(os.path.join(RAIZ, 'data'))
    sfeat = build_static_features_v6(st) if fv == 'v6' else __import__('train.v4.common', fromlist=['build_static_features']).build_static_features(st)
    asm_fn = assemble_features_v6 if fv == 'v6' else __import__('train.v4.common', fromlist=['assemble_features_for_split']).assemble_features_for_split

    feats_tr = asm_fn(X_tr, ts_tr, sfeat, st, offsets=offs, limite=None, causal_mode=bool(cfg.get('causal_mode', False)), compact_feats=bool(cfg.get('compact_feats', True)))
    feats_te = asm_fn(X_te, ts_te, sfeat, st, offsets=offs, limite=None, causal_mode=bool(cfg.get('causal_mode', False)), compact_feats=bool(cfg.get('compact_feats', True)))

    base_mode = cfg.get('base_mode', 'xi_hbias')
    if base_mode == 'xi':
        b_tr = feats_tr['Xi']
        b_te = feats_te['Xi']
    elif base_mode == 'xi_hbias':
        b_tr = feats_tr['Xi'] + ckpt['hbias_map'][feats_tr['hours_utc']]
        b_te = feats_te['Xi'] + ckpt['hbias_map'][feats_te['hours_utc']]
    else:
        raise ValueError(f'Unsupported base_mode for finetune: {base_mode}')

    xc_tr = ((feats_tr['coarse'] - norm['c_mu']) / norm['c_sd']).astype(np.float32)
    xf_tr = ((feats_tr['fine_dyn'] - norm['f_mu']) / norm['f_sd']).astype(np.float32)
    sv_tr = ((feats_tr['syn_vec'] - norm['s_mu']) / norm['s_sd']).astype(np.float32)

    xc_te = ((feats_te['coarse'] - norm['c_mu']) / norm['c_sd']).astype(np.float32)
    xf_te = ((feats_te['fine_dyn'] - norm['f_mu']) / norm['f_sd']).astype(np.float32)
    sv_te = ((feats_te['syn_vec'] - norm['s_mu']) / norm['s_sd']).astype(np.float32)

    xc_all = np.concatenate([xc_tr, xc_te], axis=0)
    xf_all = np.concatenate([xf_tr, xf_te], axis=0)
    sv_all = np.concatenate([sv_tr, sv_te], axis=0)
    b_all = np.concatenate([b_tr, b_te], axis=0)
    y_all = np.concatenate([Y_tr, teacher_test.astype(np.float32)], axis=0)
    h_all = np.concatenate([feats_tr['hours_utc'], feats_te['hours_utc']], axis=0)
    l_all = np.concatenate([feats_tr['anchor00_lead'], feats_te['anchor00_lead']], axis=0)
    sw_all = np.concatenate([
        np.ones(len(xc_tr), dtype=np.float32),
        np.full(len(xc_te), pseudo_weight, dtype=np.float32) * (feats_te['hours_utc'] > 0).astype(np.float32),
    ])

    model = _instantiate_model(arch, cfg, sfeat['grid'], sfeat['norm'])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt['state_dict'].items()})
    model.to(device)
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)
    bs = 32
    n_all = len(xc_all)
    total_steps = epochs * math.ceil(n_all / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    crit = KaggleMetricLoss(mse_mix=0.10, scored_boost=1.0).to(device)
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
        ep_l = 0.0
        nb = 0
        for i in range(0, n_all, bs):
            ig, ic = pg[i:i + bs], pc[i:i + bs]
            xc = xc_t[ig] + 0.04 * torch.randn_like(xc_t[ig])
            xf = xf_t[ic].to(device, non_blocking=True)
            xf = xf + 0.04 * torch.randn_like(xf)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                res = model(xc, xf, sv_t[ig], h_t[ig], l_t[ig])
                if is_thermo:
                    bb = b_t[ig]
                    td_base = _td_from_rh_t_torch(bb[..., 0], bb[..., 1])
                    td_pred = td_base + res[..., 0].float() * 0.12
                    t_pred = bb[..., 1] + res[..., 1].float()
                    rh_pred = torch.clamp(_rh_from_td_t_torch(td_pred, t_pred), 0.0, 100.0)
                    pred_phys = torch.stack([rh_pred, t_pred, bb[..., 2] + res[..., 2].float(), bb[..., 3] + res[..., 3].float()], dim=-1)
                else:
                    pred_phys = b_t[ig] + res.float()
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
            print(f'  [{os.path.basename(out_ckpt_path)}] ep={ep + 1:02d}/{epochs} loss={ep_l / max(nb, 1):.5f}')

    out_ckpt = copy.deepcopy(ckpt)
    out_ckpt['state_dict'] = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in ema.state_dict().items()}
    torch.save(out_ckpt, out_ckpt_path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='hold_pilot', choices=['hold_pilot', 'full'])
    ap.add_argument('--teacher_npy', default=os.path.join(AQUI, 'teacher_052115_test.npy'))
    ap.add_argument('--families', default='resunet_v6,convnext_v6,uno_v6,thermodew_v6')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--lr', type=float, default=2.5e-4)
    ap.add_argument('--pseudo_weight', type=float, default=0.5)
    ap.add_argument('--out_suffix', default='v8')
    args = ap.parse_args()

    if args.mode == 'hold_pilot':
        run_hold_pilot(epochs=args.epochs, lr=args.lr, pseudo_weight=args.pseudo_weight)
    else:
        teacher = np.load(args.teacher_npy)
        for fam in args.families.split(','):
            fam = fam.strip()
            pats = sorted(glob.glob(os.path.join(MODELS_DIR, f'{fam}_full_s*.pt')))
            for s_i, p in enumerate(pats):
                out_p = os.path.join(MODELS_DIR, f'{fam}_{args.out_suffix}_full_s{s_i}.pt')
                finetune_full_from_ckpt(p, out_p, teacher, epochs=args.epochs, lr=args.lr, pseudo_weight=args.pseudo_weight, seed=s_i)
