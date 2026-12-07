#!/usr/bin/env python3
"""MiLD training.

One entry point, ``train(cfg)``, that always returns the same dictionary
(``A_hat``/``M_hat``/``Y_hat``/``history``/``elapsed``/``n_params``/``device``)
so callers never need to know which initialisation was used.

``init`` selects how the abundance field is initialised / how the encoder starts:

  * ``fcls``   - residual encoder on top of the FCLS single-phase solution
                 (the baseline MiLD recipe, ``encoder="residual"``);
  * ``random`` - plain 1x1-conv encoder with a softmax head (``encoder="conv"``);
  * ``single`` - per-phase single-date encoders trained first, then folded into
                 MiLD and fine-tuned jointly (curriculum).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F

import core
from model import MiLDNet, SingleEncoder, _sad_mean, acos, build_mild_config, train_mild

NON_MODEL_KEYS = ('dataset', 'data', 'root', 'out_dir', 'sigma', 'figures', 'init', 'curriculum')


# ---------------------------------------------------------------------------
# single-phase initialisation from step 1
# ---------------------------------------------------------------------------
def load_single(root: Path, dataset: str, guide: str = 'fcls') -> dict:
    path = Path(root) / dataset / 'single_phase' / 'single_phase_summary.mat'
    if not path.is_file():
        raise FileNotFoundError(f'missing step-1 output: {path} (run `run.py step1` first)')
    if guide not in ('fcls', 'cls'):
        raise ValueError(f'unknown guide {guide!r}')
    d = sio.loadmat(str(path))
    return {'M_vca': np.asarray(d['M_vca'], np.float64),
            'A_fcls': np.asarray(d['A_fcls'], np.float64),
            'A_cls': np.asarray(d['A_cls'], np.float64),
            'A_guide': np.asarray(d['A_fcls' if guide == 'fcls' else 'A_cls'], np.float64)}


# ---------------------------------------------------------------------------
# curriculum branch (init="single")
# ---------------------------------------------------------------------------
def _references(ds) -> list:
    """Per-phase VCA + CLS used as the auxiliary reference (observations only)."""
    from vca import vca
    spec = ds.spec
    matrices = []
    for t, y in enumerate(ds.y):
        best_error, ref = np.inf, None
        for trial in range(8):
            np.random.seed(t * 1000 + trial)
            candidate, _ = vca(y.reshape(spec.L, -1), spec.P, snr_input=30.)
            candidate = np.maximum(candidate, 0)
            abu = core.cls_unmix_phase(y, candidate, spec)
            residual = np.linalg.norm(y.reshape(spec.L, -1) - candidate @ abu.reshape(spec.P, -1))
            if residual < best_error:
                ref, best_error = candidate, residual
        if matrices:
            ref = ref[:, list(core._hungarian(ref.T, matrices[0].T))]
        matrices.append(ref)
    return matrices


def _train_curriculum(ds, cfg: dict, verbose: bool = True) -> dict:
    spec = ds.spec
    c = dict(cfg['curriculum'])
    seed = int(c['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    core.seed_everything(seed)
    y = torch.as_tensor(ds.y_fit, dtype=torch.float32, device=device)
    t, p, l, h, w = spec.T, spec.P, spec.L, spec.H, spec.W
    mats = _references(ds)
    ref = torch.as_tensor(np.stack(mats, axis=2), device=device, dtype=y.dtype)
    options = {k: c[k] for k in ('encoder_width', 'reduction_factor', 'window',
                                 'residual_scale', 'fusion_mode', 'use_residual')}
    models, patch_ids = [], []
    for phase in range(t):
        core.seed_everything(seed + phase)
        models.append(SingleEncoder(spec.L, spec.P).to(device))
        rng = np.random.default_rng(seed + phase)
        r, col = rng.integers(h - 1, size=c['patch_count']), rng.integers(w - 1, size=c['patch_count'])
        patch_ids.append(r * (w - 1) + col)
    core.seed_everything(seed)
    net = MiLDNet(spec, zt_source='single', branches=models,
                  permutations=[list(range(p)) for _ in range(t)], **options).to(device)
    net.init_decoders(ref.cpu().numpy())
    patch = F.unfold(y, 2).transpose(1, 2).reshape(t, -1, l, 4).transpose(2, 3)
    patch = torch.stack([patch[i, index] for i, index in enumerate(patch_ids)])
    rms = torch.optim.RMSprop(list(net.branches.parameters()), lr=c['single_lr'],
                              alpha=c['rms_alpha'], eps=c['rms_epsilon'])
    joint = torch.optim.Adam(list(net.trunk.parameters()) + list(net.fusions.parameters())
                             + list(net.decoders.parameters()), lr=c['joint_lr'],
                             weight_decay=c['weight_decay'])
    raw_branch = [par for m in models for layer in (m.encoder, m.heads) for par in layer.parameters()]
    encoder_optim = torch.optim.Adam(raw_branch, lr=c['single_joint_lr'], weight_decay=c['weight_decay'])

    def aux(x):
        z = torch.stack([m.encode(x[i]) for i, m in enumerate(models)])
        decoded = torch.stack([m.decoder(z[i]) for i, m in enumerate(models)])
        return 4 * acos(F.cosine_similarity(decoded, x, dim=-1)).mean()

    def remember_guide(adopt_orders=False):
        was_training = net.training
        net.eval()
        if adopt_orders:
            mapping = [core._hungarian(m.endmembers().detach().cpu().numpy().T, mats[i].T)
                       for i, m in enumerate(models)]
            net.orders.copy_(torch.as_tensor(np.stack(mapping), device=device))
        with torch.no_grad():
            out = net.single(y)
        net.train(was_training)
        return out.detach()

    def main_step(weight, anchor):
        net.train(); net.branches.eval()
        pred, a = net(y)
        loss = (F.mse_loss(pred, y).sqrt() + _sad_mean(pred, y)
                + c['w_end'] * F.mse_loss(net.endmember_tensor(), ref)
                + c['w_guide'] * F.mse_loss(a, anchor))
        joint.zero_grad(set_to_none=True); encoder_optim.zero_grad(set_to_none=True)
        (weight * loss).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.)
        joint.step(); encoder_optim.step(); net.clamp_decoders()
        return float(loss.detach())

    t0 = time.time()
    history, guide = [], None
    for ep in range(int(c['epochs_single'])):
        net.train()
        for idx in torch.randperm(patch.shape[1], device=device).split(int(c['batch_size'])):
            rms.zero_grad(set_to_none=True)
            loss = aux(patch[:, idx]); loss.backward(); rms.step()
            for m in models:
                m.constrain()
        ramp = c['curriculum_floor'] + (1 - c['curriculum_floor']) * \
            (ep / max(c['epochs_single'] - 1, 1)) ** c['curriculum_power']
        guide = remember_guide(adopt_orders=ep + 1 == c['channel_alignment_epoch'])
        if ep + 1 == c['channel_alignment_epoch']:
            joint.state.clear(); net.init_decoders(ref.cpu().numpy())
        joint.param_groups[0]['lr'] = c['joint_lr'] * ramp
        encoder_optim.param_groups[0]['lr'] = c['single_joint_lr'] * ramp
        history.append({'epoch': ep + 1, 'aux': float(loss.detach()),
                        'mild': main_step(ramp, guide), 'mild_weight': ramp})
    guide = remember_guide()
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(joint, c['epochs_joint'], eta_min=c['joint_lr_min'])
    enc_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(encoder_optim, c['epochs_joint'],
                                                            eta_min=c['single_joint_lr_min'])
    for ep in range(int(c['epochs_joint'])):
        val = main_step(1., guide); cosine.step(); enc_cosine.step()
        history.append({'epoch': c['epochs_single'] + 1 + ep, 'mild': val, 'mild_weight': 1.})
    net.eval()
    with torch.no_grad():
        rec, a = net(y)
    series = {k: [float(h[k]) for h in history if k in h] for k in ('aux', 'mild', 'mild_weight')}
    return {'A_hat': a.cpu().numpy(), 'M_hat': net.endmember_tensor().detach().cpu().numpy(),
            'Y_hat': rec.cpu().numpy(), 'history': series, 'elapsed': time.time() - t0,
            'n_params': int(sum(p.numel() for p in net.parameters())), 'device': str(device),
            'net': net}


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def train(cfg: dict, verbose: bool = True) -> dict:
    spec = core.get_spec(cfg['dataset'], cfg.get('data'))
    ds = core.load_dataset(spec, float(cfg.get('sigma', 0.0)))
    init = str(cfg.get('init', 'fcls')).lower()
    single = load_single(Path(cfg['root']), cfg['dataset'], cfg.get('guide', 'fcls'))
    if not spec.has_truth and ds.m_ref is None:
        ds.m_ref = np.repeat(single['M_vca'][:, :, :1], spec.T, axis=2)
    if init == 'single':
        return _train_curriculum(ds, cfg, verbose=verbose)
    if init == 'random':
        cfg = dict(cfg, encoder='conv')
    result = train_mild(ds, single, build_mild_config(cfg), verbose=verbose)
    return result
