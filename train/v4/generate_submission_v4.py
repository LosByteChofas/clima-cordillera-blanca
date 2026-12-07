"""Inference and submission generator for v4 ensemble (uses models/v4/*.pt + blend_config.json)."""
import argparse
import glob
import hashlib
import json
import os
import sys
import numpy as np
import pandas as pd
import torch

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, RAIZ)

from train.v4.common import (
    VARS,
    assemble_features_for_split,
    build_static_features,
    load_raw_data,
    predict_ridge_from_state,
)
from train.v4.optimize_blend import apply_var_weights
from train.v4.train_00utc_specialist import ZeroUTCSpecialistNet
from train.v4.train_convnext_unet import build_convnext_unet
from train.v4.train_flat_dilated import build_flat_dilated
from train.v4.train_resunet import build_resunet
from train.v4.train_spectral_uno import build_spectral_uno
from train.v4.train_st_daynet import build_st_daynet, group_into_day_tensors
from train.v4.train_swin_spectral import build_swin_spectral
from train.v4.train_wind_flow_v6 import build_wind_flow_net
from train.v4.train_thermo_dew_v6 import _td_from_rh_t_torch, _rh_from_td_t_torch
from train.v4.train_stconvgru import build_stconvgru
from train.v4.train_spectral_fno_v7 import build_spectral_fno_v7
from train.v4.train_topomesh_gnn import build_topomesh_gnn
from train.v4.train_fullday_v8 import build_fullday_phys_net, _apply_td_day
from train.v4.train_specialists_v15 import build_wind_specialist, build_thermo_specialist
from train.v4.train_fullday3d_v15 import build_fullday3d_phys_net, _apply_fullday3d_output
from train.v4.train_supreme_axial3d_v16 import (
    apply_supreme_v16_output,
    build_supreme_axial3d_net,
    group_into_36h_window_tensors,
)
from train.v4.train_ortho_v16 import (
    build_spec_convnext_v16,
    build_spec_uno_v16,
    build_topomesh_v16,
)
from train.v4.features_v6 import assemble_features_v6, build_static_features_v6
from train.v4.features_v8 import assemble_features_v8, build_static_features_v8


def _instantiate_model(arch, cfg, grid, static_norm):
    if arch in ('PhysResUNet', 'ThermoDewNet'):
        return build_resunet(cfg, grid, static_norm)
    if arch == 'WindFlowNet':
        return build_wind_flow_net(cfg, grid, static_norm)
    if arch == 'ConvNeXtUNet':
        return build_convnext_unet(cfg, grid, static_norm)
    if arch == 'SpectralUNO':
        return build_spectral_uno(cfg, grid, static_norm)
    if arch == 'SwinSpectralResUNet':
        return build_swin_spectral(cfg, grid, static_norm)
    if arch == 'FullDaySTUNet':
        return build_st_daynet(cfg, grid, static_norm)
    if arch == 'STConvGRUResUNet':
        return build_stconvgru(cfg, grid, static_norm)
    if arch == 'SpectralFNOv7':
        return build_spectral_fno_v7(cfg, grid, static_norm)
    if arch == 'FlatPhysDilatedNet':
        return build_flat_dilated(cfg, grid, static_norm)
    if arch == 'TopoMeshGNN':
        return build_topomesh_gnn(cfg, grid, static_norm)
    if arch == 'FullDayPhysNet':
        return build_fullday_phys_net(cfg, grid, static_norm)
    if arch == 'FullDay3DPhysNet':
        return build_fullday3d_phys_net(cfg, grid, static_norm)
    if arch == 'WindSpecialistNet':
        return build_wind_specialist(cfg, grid, static_norm)
    if arch == 'ThermoSpecialistNet':
        return build_thermo_specialist(cfg, grid, static_norm)
    if arch == 'SupremeAxial3DNet':
        return build_supreme_axial3d_net(cfg, grid, static_norm)
    if arch == 'SpectralUNOSpecialistV16':
        return build_spec_uno_v16(cfg, grid, static_norm)
    if arch == 'ConvNeXtV2SpecialistV16':
        return build_spec_convnext_v16(cfg, grid, static_norm)
    if arch == 'TopoMeshGNNV16':
        return build_topomesh_v16(cfg, grid, static_norm)
    if arch == 'ZeroUTCSpecialistNet':
        return ZeroUTCSpecialistNet(
            c_coarse=cfg['c_coarse'],
            c_fine=cfg['c_fine'],
            c_static=cfg['c_static'],
            grid=grid,
            static_norm=static_norm,
            width=cfg.get('width', 28),
            drop=cfg.get('drop', 0.12),
        )
    raise ValueError(f'Unknown arch: {arch}')


@torch.inference_mode()
def predict_checkpoint(ckpt_path, X_raw, times, sfeat, st, feat_cache, device, sfeat_v6=None, sfeat_v8=None):
    """Run inference for one checkpoint on (N, 17, 13, 4) returning raw physical (N_out, 70, 35, 4)."""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    arch = ckpt['arch']
    cfg = ckpt['cfg']
    norm = ckpt['norm']
    fv = cfg.get('feat_version', 'v4')
    if fv in ('v8', 'v8_cross', 'v9', 'v9b', 'v10'):
        sf_use = sfeat_v8 if sfeat_v8 is not None else build_static_features_v8(st)
    elif fv == 'v6' and sfeat_v6 is not None:
        sf_use = sfeat_v6
    else:
        sf_use = sfeat

    fkey = (tuple(cfg['offsets']), bool(cfg.get('causal_mode', False)), bool(cfg.get('compact_feats', False)), fv)
    if fkey not in feat_cache:
        if fv == 'v10':
            from train.v4.features_v10 import assemble_features_v10
            feat_cache[fkey] = assemble_features_v10(
                X_raw, times, sf_use, st,
                offsets=fkey[0], limite=None, causal_mode=fkey[1], compact_feats=fkey[2],
            )
        elif fv == 'v9b':
            from train.v4.features_v9b import assemble_features_v9b
            feat_cache[fkey] = assemble_features_v9b(
                X_raw, times, sf_use, st,
                offsets=fkey[0], limite=None, causal_mode=fkey[1], compact_feats=fkey[2],
            )
        elif fv == 'v9':
            from train.v4.features_v9 import assemble_features_v9
            feat_cache[fkey] = assemble_features_v9(
                X_raw, times, sf_use, st,
                offsets=fkey[0], limite=None, causal_mode=fkey[1], compact_feats=fkey[2],
            )
        elif fv in ('v8', 'v8_cross'):
            feat_cache[fkey] = assemble_features_v8(
                X_raw, times, sf_use, st,
                offsets=fkey[0], limite=None, causal_mode=fkey[1], compact_feats=fkey[2],
                intra_day=(fv == 'v8'),
            )
        else:
            asm_fn = assemble_features_v6 if fv == 'v6' else assemble_features_for_split
            feat_cache[fkey] = asm_fn(
                X_raw, times, sf_use, st,
                offsets=fkey[0],
                limite=None,
                causal_mode=fkey[1],
                compact_feats=fkey[2],
            )
    feats = feat_cache[fkey]

    model = _instantiate_model(arch, cfg, sf_use['grid'], sf_use['norm'])
    state_fp32 = {k: v.float() if v.is_floating_point() else v for k, v in ckpt['state_dict'].items()}
    model.load_state_dict(state_fp32, strict=True)
    model.to(device).eval()

    if arch == 'ZeroUTCSpecialistNet':
        m00 = (feats['hours_utc'] == 0)
        xc = ((feats['coarse'][m00] - norm['c_mu']) / norm['c_sd']).astype(np.float32)
        xf = ((feats['fine_dyn'][m00] - norm['f_mu']) / norm['f_sd']).astype(np.float32)
        if cfg.get('base_mode', 'bias00') == 'bias00':
            base = feats['Xi'][m00] + ckpt['bias00']
        else:
            base = predict_ridge_from_state(feats, m00, ckpt['ridge_state'])
        with torch.amp.autocast('cuda', enabled=False):
            resid = model(torch.from_numpy(xc).to(device), torch.from_numpy(xf).to(device)).float().cpu().numpy()
        return (base + resid).astype(np.float32), ckpt['lo_clip'], ckpt['hi_clip']

    # Frame or full-day models
    base_mode = cfg.get('base_mode', 'xi')
    all_mask = np.ones(len(times), dtype=bool)
    if base_mode == 'xi':
        base = feats['Xi']
    elif base_mode == 'xi_hbias':
        base = feats['Xi'] + ckpt['hbias_map'][feats['hours_utc']]
    elif base_mode == 'clim':
        base = ckpt['hbias_map'][feats['hours_utc']]
    elif base_mode == 'ridge':
        base = predict_ridge_from_state(feats, all_mask, ckpt['ridge_state'])
    else:
        raise ValueError(f'Unsupported base_mode for submission: {base_mode}')

    xc = ((feats['coarse'] - norm['c_mu']) / norm['c_sd']).astype(np.float32)
    xf = ((feats['fine_dyn'] - norm['f_mu']) / norm['f_sd']).astype(np.float32)
    sv = ((feats['syn_vec'] - norm['s_mu']) / norm['s_sd']).astype(np.float32)

    if arch == 'SupremeAxial3DNet':
        pad_h = int(cfg.get('pad_h', 6))
        t_mode = str(cfg.get('target_mode', 'wind_priority'))
        days = group_into_36h_window_tensors(xc, xf, sv, base, None, times, pad_h=pad_h)
        out_days = []
        for i in range(0, len(days['xc']), 1):
            with torch.amp.autocast('cuda', enabled=False):
                r = model(
                    torch.from_numpy(days['xc'][i:i + 1]).to(device),
                    torch.from_numpy(days['xf'][i:i + 1]).to(device),
                    torch.from_numpy(days['sv'][i:i + 1]).to(device),
                    torch.from_numpy(days['h'][i:i + 1]).to(device),
                    torch.from_numpy(days['l'][i:i + 1]).to(device),
                    torch.from_numpy(days['valid'][i:i + 1]).to(device),
                ).float()
                bb = torch.from_numpy(days['base'][i:i + 1]).to(device)
                p = apply_supreme_v16_output(bb, r, t_mode).cpu().numpy()
            out_days.append(p)
        pred_days = np.concatenate(out_days, axis=0)
        pred_raw = np.stack([pred_days[di, tp] for di, tp in days['rev_map']], axis=0).astype(np.float32)
        return pred_raw, ckpt['lo_clip'], ckpt['hi_clip']

    if arch in ('FullDaySTUNet', 'FullDayPhysNet', 'FullDay3DPhysNet'):
        days = group_into_day_tensors(xc, xf, sv, base, None, times)
        out_days = []
        use_td = bool(cfg.get('use_td_head', False))
        t_mode = str(cfg.get('target_mode', 'all_td'))
        for i in range(0, len(days['xc']), 1):
            with torch.amp.autocast('cuda', enabled=False):
                r = model(
                    torch.from_numpy(days['xc'][i:i + 1]).to(device),
                    torch.from_numpy(days['xf'][i:i + 1]).to(device),
                    torch.from_numpy(days['sv'][i:i + 1]).to(device),
                    torch.from_numpy(days['h'][i:i + 1]).to(device),
                    torch.from_numpy(days['l'][i:i + 1]).to(device),
                    torch.from_numpy(days['valid'][i:i + 1]).to(device),
                ).float()
                if arch == 'FullDay3DPhysNet':
                    bb = torch.from_numpy(days['base'][i:i + 1]).to(device)
                    p = _apply_fullday3d_output(bb, r, t_mode).cpu().numpy()
                elif use_td:
                    bb = torch.from_numpy(days['base'][i:i + 1]).to(device)
                    p = _apply_td_day(bb, r).cpu().numpy()
                else:
                    p = days['base'][i:i + 1] + r.cpu().numpy()
            out_days.append(p)
        pred_days = np.concatenate(out_days, axis=0)
        pred_raw = np.stack([pred_days[di, hs] for di, hs in days['rev_map']], axis=0).astype(np.float32)
        return pred_raw, ckpt['lo_clip'], ckpt['hi_clip']

    # Frame models
    xc_t = torch.from_numpy(xc)
    xf_t = torch.from_numpy(xf)
    sv_t = torch.from_numpy(sv)
    h_t = torch.from_numpy(feats['hours_utc']).long()
    l_t = torch.from_numpy(feats['anchor00_lead']).float()
    resids = []
    for i in range(0, len(xc_t), 16):
        with torch.amp.autocast('cuda', enabled=False):
            r = model(
                xc_t[i:i + 16].to(device),
                xf_t[i:i + 16].to(device),
                sv_t[i:i + 16].to(device),
                h_t[i:i + 16].to(device),
                l_t[i:i + 16].to(device),
            )
            if arch == 'ThermoDewNet':
                bb_b = torch.from_numpy(base[i:i + 16]).to(device)
                td_gfs = _td_from_rh_t_torch(bb_b[..., 0], bb_b[..., 1])
                t_pred = bb_b[..., 1] + r[..., 1].float()
                td_pred = td_gfs + r[..., 0].float() * 0.12
                rh_pred = torch.clamp(_rh_from_td_t_torch(td_pred, t_pred), 0.0, 100.0)
                pred_b = torch.stack([rh_pred, t_pred, bb_b[..., 2] + r[..., 2].float(), bb_b[..., 3] + r[..., 3].float()], dim=-1)
                resids.append((pred_b - bb_b).cpu().numpy())
            elif arch == 'WindSpecialistNet':
                res4 = torch.zeros((len(r), 70, 35, 4), dtype=torch.float32, device=device)
                res4[..., 2:4] = r.float()
                resids.append(res4.cpu().numpy())
            elif arch == 'ThermoSpecialistNet':
                bb_b = torch.from_numpy(base[i:i + 16]).to(device)
                td_gfs = _td_from_rh_t_torch(bb_b[..., 0], bb_b[..., 1])
                t_pred = bb_b[..., 1] + r[..., 1].float()
                td_pred = td_gfs + r[..., 0].float() * 0.12
                rh_pred = torch.clamp(_rh_from_td_t_torch(td_pred, t_pred), 0.0, 100.0)
                res4 = torch.zeros_like(bb_b)
                res4[..., 0] = rh_pred - bb_b[..., 0]
                res4[..., 1] = t_pred - bb_b[..., 1]
                resids.append(res4.cpu().numpy())
            elif arch in ('SpectralUNOSpecialistV16', 'ConvNeXtV2SpecialistV16', 'TopoMeshGNNV16'):
                bb_b = torch.from_numpy(base[i:i + 16]).to(device)
                pred_b = apply_supreme_v16_output(bb_b, r.float(), str(cfg.get('target_mode', 'wind_priority')))
                resids.append((pred_b - bb_b).cpu().numpy())
            else:
                resids.append(r.float().cpu().numpy())
    pred_raw = (base + np.concatenate(resids, axis=0)).astype(np.float32)
    return pred_raw, ckpt['lo_clip'], ckpt['hi_clip']


def generate_submission(models_dir, blend_json, out_csv, data_dir='data'):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _, Y_tr, ts_tr, X_te, ts_te, st = load_raw_data(data_dir)
    sfeat = build_static_features(st)
    sfeat_v6 = build_static_features_v6(st)

    with open(blend_json, 'r', encoding='utf-8') as f:
        bcfg = json.load(f)

    fams = bcfg['families']
    fams_00 = bcfg['families_00']
    W_rest = np.array(bcfg['W_rest_joint'], dtype=np.float64)
    W_00 = np.array(bcfg['W_00_joint'], dtype=np.float64)

    feat_cache = {}
    fam_preds = {}
    lo_clip = hi_clip = None

    for fam in fams:
        if fam == 'ctrl_w128':
            from train.cnn_inferencia import cargar_cnn, ordenar_checkpoints, predecir as predecir_cnn
            ens_paths = sorted(glob.glob(os.path.join(RAIZ, 'models', 'ensamble', 'net_*.pt')))
            assert ens_paths, 'Missing models/ensamble/net_*.pt for ctrl_w128'
            cks = [cargar_cnn(p) for p in ens_paths]
            ens_paths, cks = ordenar_checkpoints(ens_paths, cks)
            suma = None
            for c in cks:
                pr_c = predecir_cnn(c, X_te, ts_te, recortar=False)
                suma = pr_c.astype(np.float64) if suma is None else suma + pr_c.astype(np.float64)
            fam_preds[fam] = suma / len(cks)
            if os.environ.get('USE_LEGACY_V3', '0') == '1':
                from train.modelo_v3 import cargar_modelo, predecir_desde_gfs
                v3_path = os.path.join(RAIZ, 'models', 'modelo_v3.pt')
                if os.path.exists(v3_path):
                    P_v3 = predecir_desde_gfs(cargar_modelo(v3_path), X_te, ts_te, st).astype(np.float64)
                    fam_preds[fam] = 0.85 * fam_preds[fam] + 0.15 * P_v3
                    print('Blended legacy ctrl_w128 (0.85) + modelo_v3.pt (0.15)', flush=True)
            print(f'Loaded legacy ctrl_w128: {len(cks)} checkpoints from models/ensamble/', flush=True)
            continue

        paths = sorted(glob.glob(os.path.join(models_dir, f'{fam}_full_s*.pt')))
        assert paths, f'No checkpoints matching {fam}_full_s*.pt in {models_dir}'
        arrs = []
        for p in paths:
            pr, lo, hi = predict_checkpoint(p, X_te, ts_te, sfeat, st, feat_cache, device, sfeat_v6=sfeat_v6)
            arrs.append(pr)
            lo_clip, hi_clip = lo, hi
        fam_preds[fam] = np.mean(arrs, axis=0).astype(np.float64)
        print(f'Loaded family {fam}: {len(paths)} seeds', flush=True)

    # Global prediction
    P_global = apply_var_weights(fam_preds, fams, W_rest)

    # 00 UTC regime predictions (global families at h==0 + 00-UTC specialist checkpoints)
    h_te = np.array([int(str(t)[-2:]) for t in ts_te])
    m00 = (h_te == 0)
    preds_00 = {f: fam_preds[f][m00] for f in fams}
    for f0 in fams_00:
        if f0 in fams:
            continue
        paths00 = sorted(glob.glob(os.path.join(models_dir, f'{f0}_full_s*.pt')))
        assert paths00, f'No 00 UTC checkpoints matching {f0}_full_s*.pt'
        arrs00 = [predict_checkpoint(p, X_te, ts_te, sfeat, st, feat_cache, device, sfeat_v6=sfeat_v6)[0] for p in paths00]
        preds_00[f0] = np.mean(arrs00, axis=0).astype(np.float64)
        print(f'Loaded 00-UTC specialist {f0}: {len(paths00)} seeds', flush=True)

    P = P_global.copy()
    P[m00] = apply_var_weights(preds_00, fams_00, W_00)
    P = np.clip(P, lo_clip, hi_clip).astype(np.float32)

    # Distribution sanity check vs June train & test GFS
    sc_te = (h_te % 3 == 0)
    print('\n=== Distribution Sanity Check (Test Scored Hours Jul-Aug vs June Train) ===')
    june_m = np.array([str(t).startswith('202406') and int(str(t)[-2:]) % 3 == 0 for t in ts_tr])
    print('June Train Y mean:', np.round(Y_tr[june_m].mean(axis=(0, 1, 2)), 3))
    print('Test Pred  P mean:', np.round(P[sc_te].mean(axis=(0, 1, 2)), 3))
    print('Test Pred  P std :', np.round(P[sc_te].std(axis=(0, 1, 2)), 3))

    # Build submission CSV matching sample_submission.csv exact IDs and order
    sample_path = os.path.join(data_dir, 'sample_submission.csv')
    ids = pd.read_csv(sample_path)['id']
    pos = {str(k): i for i, k in enumerate(ts_te)}
    parts = ids.str.split('_', expand=True)
    ti = parts[0].map(pos).values
    ri = parts[1].astype(int).values
    ci = parts[2].astype(int).values

    sub = pd.DataFrame({'id': ids})
    for k, v in enumerate(VARS):
        sub[v] = P[ti, ri, ci, k].round(4)

    assert len(sub) == 646800, f'Expected 646800 rows, got {len(sub)}'
    assert sub['id'].is_unique
    assert np.isfinite(sub[list(VARS)].to_numpy()).all(), 'Found non-finite predictions!'
    sub.to_csv(out_csv, index=False)
    md5 = hashlib.md5(open(out_csv, 'rb').read()).hexdigest()[:12]
    print(f'Wrote {out_csv}: {sub.shape} md5={md5}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models_dir', default=os.path.join(RAIZ, 'models', 'v4'))
    ap.add_argument('--blend_json', default=os.path.join(AQUI, 'blend_config.json'))
    ap.add_argument('--salida', default=os.path.join(RAIZ, 'submission_v4.csv'))
    args = ap.parse_args()
    generate_submission(args.models_dir, args.blend_json, args.salida, data_dir=os.path.join(RAIZ, 'data'))
