"""Phase 4A: ThermoDewNet v6 — Exact differentiable (Td, T) -> RH Magnus-Tetens formulation.

Predicts residual adjustments to (Td, T, U, V) and computes RH physically from (Td, T):
    RH = 100 * es(Td) / es(T)
providing genuine physical diversity vs direct RH regression during seasonal dry-season shifts.
"""
import copy
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import KaggleMetricLoss, eval_to_log_row, evaluate_predictions, format_eval, log_experiment
from train.v4.train_resunet import build_resunet
from train.v4.trainer_base import prepare_frame_split_data


def _td_from_rh_t_torch(rh, t_k):
    t_c = t_k - 273.15
    es = 6.112 * torch.exp(torch.clamp(17.67 * t_c / torch.clamp(t_c + 243.5, min=50.0), -20.0, 20.0))
    e = torch.clamp(rh, 1.0, 110.0) * 0.01 * es
    ln_e = torch.log(torch.clamp(e, min=1e-3) / 6.112)
    td_c = (243.5 * ln_e) / torch.clamp(17.67 - ln_e, min=1.0)
    return td_c + 273.15


def _rh_from_td_t_torch(td_k, t_k):
    td_c = td_k - 273.15
    t_c = t_k - 273.15
    arg_td = torch.clamp(17.67 * td_c / torch.clamp(td_c + 243.5, min=50.0), -20.0, 20.0)
    arg_t = torch.clamp(17.67 * t_c / torch.clamp(t_c + 243.5, min=50.0), -20.0, 20.0)
    return 100.0 * torch.exp(torch.clamp(arg_td - arg_t, -10.0, 2.0))


def run_thermo_dew_v6(
    split='dev',
    seed=0,
    offsets=(-6, -3, -2, -1, 0, 1, 2, 3, 6),
    feat_version='v6',
    recency_half_life=60.0,
    epochs=30,
    batch_size=32,
    lr=1.2e-3,
    wd=8e-2,
    noise_std=0.09,
    ema_decay=0.99,
    name='thermodew_v6',
    save_oof=False,
    save_ckpt=False,
    data_dir=os.path.join(RAIZ, 'data'),
):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    t0 = time.time()

    bundle = prepare_frame_split_data(
        split=split, offsets=offsets, causal_mode=False, base_mode='xi',
        compact_feats=True, feat_version=feat_version, recency_half_life=recency_half_life,
        data_dir=data_dir,
    )
    sfeat = bundle['sfeat']
    mcfg = dict(
        c_coarse=int(bundle['xc_tr'].shape[1]),
        c_fine=int(bundle['xf_tr'].shape[1]),
        c_static=int(sfeat['norm'].shape[0]),
        syn_dim=int(bundle['sv_tr'].shape[1]),
        offsets=list(offsets),
        causal_mode=False,
        base_mode='xi',
        compact_feats=True,
        feat_version=feat_version,
        recency_half_life=recency_half_life,
        width=32, coarse_w=48, static_map_ch=8,
        drop_path=0.08, drop2d=0.14, use_syn_cond=False, dual_head=True, use_attn=False,
    )
    model = build_resunet(mcfg, sfeat['grid'], sfeat['norm']).to(device)
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_tr = len(bundle['xc_tr'])
    steps_per_ep = math.ceil(n_tr / batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = min(2 * steps_per_ep, total_steps // 5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / max(warmup_steps, 1) if st < warmup_steps
        else 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup_steps) / max(total_steps - warmup_steps, 1)))
    )
    crit = KaggleMetricLoss(mse_mix=0.0, scored_boost=1.0).to(device)

    xc_t = torch.from_numpy(bundle['xc_tr']).to(device)
    xf_t = torch.from_numpy(bundle['xf_tr']).pin_memory()
    sv_t = torch.from_numpy(bundle['sv_tr']).to(device)
    h_t = torch.from_numpy(bundle['h_tr']).long().to(device)
    l_t = torch.from_numpy(bundle['l_tr']).float().to(device)
    b_t = torch.from_numpy(bundle['b_tr']).float().to(device)
    y_t = torch.from_numpy(bundle['y_tr']).float().to(device)
    sw_t = torch.from_numpy(bundle['sw_tr']).float().to(device)

    ema_params = list(ema_model.parameters())
    mod_params = list(model.parameters())

    def _apply_td_physics(bb, resid):
        # resid[..., 0] is scaled by S_SCALE[0]=25.36 -> rescale to ~2.5 K for Td residual!
        td_gfs = _td_from_rh_t_torch(bb[..., 0], bb[..., 1])
        d_td = resid[..., 0] * 0.12  # ~3 K scale
        t_pred = bb[..., 1] + resid[..., 1]
        td_pred = td_gfs + d_td
        rh_pred = torch.clamp(_rh_from_td_t_torch(td_pred, t_pred), 0.0, 100.0)
        u_pred = bb[..., 2] + resid[..., 2]
        v_pred = bb[..., 3] + resid[..., 3]
        return torch.stack([rh_pred, t_pred, u_pred, v_pred], dim=-1)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n_tr)
        perm_g = torch.from_numpy(perm).to(device)
        perm_c = torch.from_numpy(perm)
        ep_loss = 0.0
        n_b = 0
        for i in range(0, n_tr, batch_size):
            ig = perm_g[i:i + batch_size]
            ic = perm_c[i:i + batch_size]
            xc = xc_t[ig] + noise_std * torch.randn_like(xc_t[ig])
            xf = xf_t[ic].to(device, non_blocking=True)
            xf = xf + noise_std * torch.randn_like(xf)
            opt.zero_grad(set_to_none=True)
            resid = model(xc, xf, sv_t[ig], h_t[ig], l_t[ig])
            pred_phys = _apply_td_physics(b_t[ig], resid)
            loss = crit(pred_phys, y_t[ig], hours_utc=h_t[ig], sample_weight=sw_t[ig])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod_params, 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                torch._foreach_mul_(ema_params, ema_decay)
                torch._foreach_add_(ema_params, [p.detach() for p in mod_params], alpha=1.0 - ema_decay)
            ep_loss += float(loss.detach())
            n_b += 1
        if ep == 0 or (ep + 1) % 10 == 0 or ep == epochs - 1:
            print(f'[{name} {split} s{seed}] ep {ep+1}/{epochs} loss={ep_loss/n_b:.4f} ({time.time()-t0:.1f}s)', flush=True)

    ema_model.eval()
    if bundle['va_mask'].any():
        xc_va = torch.from_numpy(bundle['xc_va'])
        xf_va = torch.from_numpy(bundle['xf_va'])
        sv_va = torch.from_numpy(bundle['sv_va'])
        h_va = torch.from_numpy(bundle['h_va']).long()
        l_va = torch.from_numpy(bundle['l_va']).float()
        b_va = torch.from_numpy(bundle['b_va']).float()
        preds = []
        with torch.inference_mode():
            for i in range(0, len(xc_va), 64):
                r = ema_model(xc_va[i:i+64].to(device), xf_va[i:i+64].to(device), sv_va[i:i+64].to(device), h_va[i:i+64].to(device), l_va[i:i+64].to(device))
                preds.append(_apply_td_physics(b_va[i:i+64].to(device), r).cpu().numpy())
        pred_raw = np.concatenate(preds, axis=0)
        pred_clip = np.clip(pred_raw, bundle['lo_clip'], bundle['hi_clip']).astype(np.float32)
        res = evaluate_predictions(pred_clip, bundle['y_va'], bundle['ts_va'], label=f'{name}_{split}_s{seed}')
        print(format_eval(res), flush=True)
        log_experiment(os.path.join(AQUI, 'experiment_log.csv'), eval_to_log_row(res, split, time.time() - t0, 'Phase4A ThermoDewNet Td->RH'))
        if save_oof:
            os.makedirs(os.path.join(AQUI, 'oof'), exist_ok=True)
            np.save(os.path.join(AQUI, 'oof', f'{name}_{split}_s{seed}.npy'), pred_raw.astype(np.float32))

    if save_ckpt:
        ckpt_dir = os.path.join(RAIZ, 'models', 'v4')
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f'{name}_{split}_s{seed}.pt')
        torch.save({
            'arch': 'ThermoDewNet',
            'state_dict': {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in ema_model.state_dict().items()},
            'cfg': mcfg,
            'norm': bundle['norm'],
            'lo_clip': bundle['lo_clip'],
            'hi_clip': bundle['hi_clip'],
            'seed': seed,
        }, ckpt_path)
        print(f'Saved checkpoint {ckpt_path}', flush=True)
